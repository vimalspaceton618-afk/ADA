import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.data import DataLoader, Dataset

# ---------- 1. Rotary Embedding ----------
class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_seq_len=4096):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        t = torch.arange(max_seq_len, device=inv_freq.device).type_as(inv_freq)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().unsqueeze(0).unsqueeze(0))
        self.register_buffer("sin_cached", emb.sin().unsqueeze(0).unsqueeze(0))

    def forward(self, x, seq_dim=2):
        cos = self.cos_cached[:, :, :x.size(seq_dim), :]
        sin = self.sin_cached[:, :, :x.size(seq_dim), :]
        def rotate_half(xx):
            x1, x2 = xx.chunk(2, dim=-1)
            return torch.cat((-x2, x1), dim=-1)
        return x * cos + rotate_half(x) * sin

# ---------- 2. Dynamic Sparse Attention ----------
class DynamicSparseAttention(nn.Module):
    def __init__(self, d_model, n_heads=8, dropout=0.1, keep_ratio=0.6):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.keep_ratio = keep_ratio
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.head_gate = nn.Sequential(
            nn.Linear(d_model, n_heads),
            nn.Sigmoid()
        )
        self.rotary = RotaryEmbedding(self.d_head)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        gate_scores = self.head_gate(x.mean(dim=1))
        k_keep = max(1, int(self.n_heads * self.keep_ratio))
        topk_vals, topk_idx = torch.topk(gate_scores, k_keep, dim=-1)
        
        # STE: hard forward, soft backward
        mask_hard = torch.zeros_like(gate_scores).scatter(1, topk_idx, 1.0)
        mask_soft = mask_hard.detach() - gate_scores.detach() + gate_scores

        q = self.rotary(q, seq_dim=2)
        k = self.rotary(k, seq_dim=2)

        out_list = []
        for b in range(B):
            idx = topk_idx[b]
            q_b = q[b, idx]
            k_b = k[b, idx]
            v_b = v[b, idx]
            attn = (q_b @ k_b.transpose(-2, -1)) / math.sqrt(self.d_head)
            attn = F.softmax(attn, dim=-1)
            attn = self.dropout(attn)
            out_b = attn @ v_b
            out_b = out_b * topk_vals[b].view(-1, 1, 1)
            out_list.append(out_b)

        full_out = torch.zeros(B, self.n_heads, T, self.d_head, device=x.device)
        for b in range(B):
            full_out[b, topk_idx[b]] = out_list[b]

        out = full_out.transpose(1, 2).reshape(B, T, C)
        return self.proj(out)

# ---------- 3. HyperNetwork FFN ----------
class HyperFFN(nn.Module):
    def __init__(self, d_model, d_ff, rank=8):
        super().__init__()
        self.rank = rank
        self.W1 = nn.Parameter(torch.randn(d_model, d_ff) / math.sqrt(d_model))
        self.W2 = nn.Parameter(torch.randn(d_ff, d_model) / math.sqrt(d_ff))
        self.hyper = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, rank * (d_model + d_ff))
        )

    def forward(self, x):
        if x.dim() == 3:
            B, T, C = x.shape
            pooled = x.mean(dim=1)
            weights = self.hyper(pooled)
            split = self.rank * C
            A = weights[:, :split].reshape(B, C, self.rank)
            B_w = weights[:, split:].reshape(B, self.rank, self.d_ff)
            delta_W1 = A @ B_w
            out = torch.einsum('btc,bcf->btf', x, self.W1.unsqueeze(0) + delta_W1)
            out = F.gelu(out)
            out = torch.einsum('btf,fc->btc', out, self.W2)
        else:
            N, C = x.shape
            pooled = x.mean(dim=0, keepdim=True)
            weights = self.hyper(pooled)
            split = self.rank * C
            A = weights[:, :split].reshape(1, C, self.rank)
            B_w = weights[:, split:].reshape(1, self.rank, self.d_ff)
            delta_W1 = A @ B_w
            out = torch.einsum('nc,cf->nf', x, self.W1 + delta_W1.squeeze(0))
            out = F.gelu(out)
            out = torch.einsum('nf,fc->nc', out, self.W2)
        return out

# ---------- 4. External Differentiable Memory ----------
class ExternalMemory(nn.Module):
    def __init__(self, d_model, mem_size=1024, d_mem=128):
        super().__init__()
        self.mem_size = mem_size
        self.d_mem = d_mem
        self.K = nn.Parameter(torch.randn(mem_size, d_mem) * 0.01)
        self.V = nn.Parameter(torch.randn(mem_size, d_mem) * 0.01)
        self.register_buffer('lru_score', torch.zeros(mem_size))
        self.q_proj = nn.Linear(d_model, d_mem)
        self.k_proj = nn.Linear(d_model, d_mem)
        self.v_proj = nn.Linear(d_mem, d_model)

    def forward(self, x):
        q = self.q_proj(x)
        N = q.shape[0]
        sim = F.cosine_similarity(q.unsqueeze(1), self.K.unsqueeze(0), dim=-1)
        attn = F.softmax(sim / 0.1, dim=-1)
        read = attn @ self.V
        read = self.v_proj(read)

        with torch.no_grad():
            write_keys = self.k_proj(x)
            k_avg = write_keys.mean(dim=0, keepdim=True)
            v_avg = k_avg
            idx = torch.argmax(self.lru_score).item()
            self.K.data[idx] = 0.1 * k_avg.squeeze() + 0.9 * self.K.data[idx]
            self.V.data[idx] = 0.1 * v_avg.squeeze() + 0.9 * self.V.data[idx]
            self.lru_score.data[idx] = 0
            self.lru_score.data += 1
        return x + read

# ---------- 5. ADA Block ----------
class ADABlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, mem_size=1024, d_mem=128):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = DynamicSparseAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.mem = ExternalMemory(d_model, mem_size, d_mem)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = HyperFFN(d_model, d_ff)

    def forward(self, x):
        if x.dim() == 2:
            x_unsq = x.unsqueeze(0)
            attn_out = self.attn(self.norm1(x_unsq)).squeeze(0)
        else:
            attn_out = self.attn(self.norm1(x))
        x = x + attn_out

        x = self.norm2(x)
        x = x + self.mem(x)

        x = self.norm3(x)
        x = x + self.ffn(x)
        return x

# ---------- 6. ADA Model (Full) ----------
class ADA(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, d_ff, num_layers=6, mem_size=1024, d_mem=128):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            ADABlock(d_model, n_heads, d_ff, mem_size, d_mem) for _ in range(num_layers)
        ])
        self.routers = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, 1), nn.Sigmoid()) for _ in range(num_layers)
        ])
        self.norm_final = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self.exit_threshold = 0.75
        self.pos_embed = nn.Embedding(4096, d_model)

    def forward(self, input_ids):
        B, T = input_ids.shape
        x = self.embed(input_ids)
        pos = self.pos_embed(torch.arange(T, device=x.device)).unsqueeze(0)
        x = x + pos

        N = B * T
        x_flat = x.view(N, -1)
        active_mask = torch.ones(N, dtype=torch.bool, device=x.device)
        depth_used = torch.zeros(N, dtype=torch.long, device=x.device)

        for layer_idx, (block, router) in enumerate(zip(self.blocks, self.routers)):
            active_indices = torch.where(active_mask)[0]
            if active_indices.numel() == 0:
                break

            x_active = x_flat[active_indices]
            x_active_out = block(x_active)

            exit_prob = router(x_active_out).squeeze(-1)
            exit_decision = exit_prob > self.exit_threshold
            exit_global = active_indices[exit_decision]
            depth_used[exit_global] = layer_idx + 1

            # Safe rebuild
            x_flat_new = torch.zeros_like(x_flat)
            x_flat_new[active_indices] = x_active_out
            inactive_indices = torch.where(~active_mask)[0]
            if inactive_indices.numel() > 0:
                x_flat_new[inactive_indices] = x_flat[inactive_indices]
            x_flat = x_flat_new
            active_mask[exit_global] = False

        # Final norm and head
        active_indices = torch.where(active_mask)[0]
        if active_indices.numel() > 0:
            x_flat_new = torch.zeros_like(x_flat)
            x_flat_new[active_indices] = self.norm_final(x_flat[active_indices])
            inactive_indices = torch.where(~active_mask)[0]
            if inactive_indices.numel() > 0:
                x_flat_new[inactive_indices] = x_flat[inactive_indices]
            x_flat = x_flat_new

        logits = self.lm_head(x_flat).view(B, T, -1)
        depth_map = depth_used.view(B, T)
        return logits, depth_map

# ---------- 7. Training Example (PyTorch) ----------
class DummyDataset(Dataset):
    def __init__(self, vocab_size, seq_len, num_samples=500):
        self.data = torch.randint(0, vocab_size, (num_samples, seq_len))
    def __len__(self): return len(self.data)
    def __getitem__(self, i): return self.data[i]

def train_torch():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training ADA on {device}")
    vocab_size, d_model, n_heads, d_ff = 5000, 256, 8, 512
    seq_len, batch_size, epochs, lr = 64, 8, 5, 1e-3

    model = ADA(vocab_size, d_model, n_heads, d_ff, num_layers=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    dataset = DummyDataset(vocab_size, seq_len, num_samples=500)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in loader:
            batch = batch.to(device)
            logits, depth = model(batch)
            loss = criterion(logits[:, :-1].contiguous().view(-1, vocab_size),
                             batch[:, 1:].contiguous().view(-1))
            depth_penalty = 0.01 * depth.float().mean()
            loss = loss + depth_penalty
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        avg_depth = depth.float().mean().item()
        print(f"Epoch {epoch+1}: Loss {total_loss/len(loader):.4f}, Avg Depth {avg_depth:.2f}/{len(model.blocks)}")

if __name__ == "__main__":
    train_torch()