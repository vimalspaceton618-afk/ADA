import jax
import jax.numpy as jnp
from flax import linen as nn
import math

# ---------- 1. Rotary Embedding ----------
class RotaryEmbedding(nn.Module):
    dim: int
    max_seq_len: int = 4096
    
    def setup(self):
        inv_freq = 1.0 / (10000 ** (jnp.arange(0, self.dim, 2) / self.dim))
        t = jnp.arange(self.max_seq_len)
        freqs = jnp.einsum('i,j->ij', t, inv_freq)
        emb = jnp.concatenate([freqs, freqs], axis=-1)
        self.cos_cached = jnp.cos(emb)[None, None, :, :]
        self.sin_cached = jnp.sin(emb)[None, None, :, :]

    def __call__(self, x, seq_dim=2):
        cos = jnp.take(self.cos_cached, jnp.arange(x.shape[seq_dim]), axis=seq_dim)
        sin = jnp.take(self.sin_cached, jnp.arange(x.shape[seq_dim]), axis=seq_dim)
        
        def rotate_half(xx):
            x1, x2 = jnp.split(xx, 2, axis=-1)
            return jnp.concatenate([-x2, x1], axis=-1)
            
        return x * cos + rotate_half(x) * sin

# ---------- 2. Dynamic Sparse Attention ----------
class DynamicSparseAttention(nn.Module):
    d_model: int
    n_heads: int = 8
    keep_ratio: float = 0.6
    
    def setup(self):
        self.d_head = self.d_model // self.n_heads
        self.qkv = nn.Dense(3 * self.d_model, use_bias=False)
        self.proj = nn.Dense(self.d_model, use_bias=False)
        self.head_gate = nn.Sequential([nn.Dense(self.n_heads), nn.sigmoid])
        self.rotary = RotaryEmbedding(self.d_head)

    def __call__(self, x, deterministic=True):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q, k, v = [jnp.transpose(t, (0, 2, 1, 3)) for t in (q, k, v)]

        gate_scores = self.head_gate(x.mean(axis=1))
        k_keep = max(1, int(self.n_heads * self.keep_ratio))
        topk_vals, topk_idx = jax.lax.top_k(gate_scores, k_keep)

        q, k = self.rotary(q), self.rotary(k)

        # FIXED: Vectorized head gathering instead of Python for-loops
        def gather_heads(q_b, k_b, v_b, idx_b, vals_b):
            q_s, k_s, v_s = q_b[idx_b], k_b[idx_b], v_b[idx_b]
            attn = (q_s @ jnp.transpose(k_s, (0, 2, 1))) / math.sqrt(self.d_head)
            attn = nn.softmax(attn, axis=-1)
            out = attn @ v_s
            res = jnp.zeros((self.n_heads, T, self.d_head), dtype=q_b.dtype)
            return res.at[idx_b].set(out * vals_b[:, None, None])

        full_out = jax.vmap(gather_heads)(q, k, v, topk_idx, topk_vals)
        out = jnp.transpose(full_out, (0, 2, 1, 3)).reshape(B, T, C)
        return self.proj(out)

# ---------- 3. HyperNetwork FFN ----------
class HyperFFN(nn.Module):
    d_model: int
    d_ff: int
    rank: int = 8
    
    def setup(self):
        self.W1 = self.param('W1', nn.initializers.variance_scaling(1.0, 'fan_in', 'normal'),
                             (self.d_model, self.d_ff))
        self.W2 = self.param('W2', nn.initializers.variance_scaling(1.0, 'fan_in', 'normal'),
                             (self.d_ff, self.d_model))
        self.hyper = nn.Sequential([
            nn.Dense(64),
            nn.relu,
            nn.Dense(self.rank * (self.d_model + self.d_ff))
        ])

    def __call__(self, x):
        is_3d = (x.ndim == 3)
        if not is_3d:
            x = x[None, ...] # temporarily expand to 3D for consistent math
            
        B, T, C = x.shape
        pooled = x.mean(axis=1)
        weights = self.hyper(pooled)
        split = self.rank * C
        
        A = weights[:, :split].reshape(B, C, self.rank)
        B_w = weights[:, split:].reshape(B, self.rank, self.d_ff)
        delta_W1 = A @ B_w
        
        out = jnp.einsum('btc,bcf->btf', x, self.W1[None, :, :] + delta_W1)
        out = nn.gelu(out)
        out = jnp.einsum('btf,fc->btc', out, self.W2)
        
        return out.squeeze(0) if not is_3d else out

# ---------- 4. External Memory ----------
class ExternalMemory(nn.Module):
    d_model: int
    mem_size: int = 1024
    d_mem: int = 128
    
    def setup(self):
        self.K = self.param('K', nn.initializers.normal(0.01), (self.mem_size, self.d_mem))
        self.V = self.param('V', nn.initializers.normal(0.01), (self.mem_size, self.d_mem))
        self.q_proj = nn.Dense(self.d_mem, use_bias=False)
        self.v_proj = nn.Dense(self.d_model, use_bias=False)

    def __call__(self, x):
        q = self.q_proj(x)
        # FIXED: Made einsum compatible with both 2D and 3D inputs
        sim = jnp.einsum('...d,md->...m', q, self.K)
        
        q_norm = jnp.linalg.norm(q, axis=-1, keepdims=True) + 1e-6
        K_norm = jnp.linalg.norm(self.K, axis=-1, keepdims=True).T + 1e-6
        
        sim = sim / (q_norm * K_norm)
        attn = nn.softmax(sim / 0.1, axis=-1)
        
        read = attn @ self.V
        return x + self.v_proj(read)

# ---------- 5. ChronoNyx Block ----------
class ChronoNyxBlock(nn.Module):
    d_model: int
    n_heads: int
    d_ff: int
    mem_size: int = 1024
    d_mem: int = 128
    
    def setup(self):
        self.norm1 = nn.LayerNorm(self.d_model)
        self.attn = DynamicSparseAttention(self.d_model, self.n_heads)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.mem = ExternalMemory(self.d_model, self.mem_size, self.d_mem)
        self.norm3 = nn.LayerNorm(self.d_model)
        self.ffn = HyperFFN(self.d_model, self.d_ff)

    def __call__(self, x, deterministic=True):
        if x.ndim == 2:
            x_unsq = x[None, :, :]
            attn_out = self.attn(self.norm1(x_unsq), deterministic=deterministic).squeeze(0)
        else:
            attn_out = self.attn(self.norm1(x), deterministic=deterministic)
            
        x = x + attn_out
        x = x + self.mem(self.norm2(x))
        x = x + self.ffn(self.norm3(x))
        return x

# ---------- 6. ChronoNyx Model ----------
class ChronoNyx(nn.Module):
    vocab_size: int
    d_model: int
    n_heads: int
    d_ff: int
    num_layers: int = 4
    mem_size: int = 1024
    d_mem: int = 128
    max_active: int = 512
    exit_threshold: float = 0.75

    def setup(self):
        self.embed = nn.Embed(self.vocab_size, self.d_model)
        self.pos_embed = nn.Embed(4096, self.d_model)
        self.blocks = [ChronoNyxBlock(self.d_model, self.n_heads, self.d_ff, self.mem_size, self.d_mem)
                       for _ in range(self.num_layers)]
        self.routers = [nn.Sequential([nn.Dense(1), nn.sigmoid]) for _ in range(self.num_layers)]
        self.norm_final = nn.LayerNorm(self.d_model)

    def __call__(self, input_ids, deterministic=True, return_depth=False):
        B, T = input_ids.shape
        x = self.embed(input_ids) + self.pos_embed(jnp.arange(T))[None, :, :]
        N = B * T
        
        x_flat = x.reshape(N, -1)
        active_mask = jnp.ones(N, dtype=bool)
        depth_used = jnp.zeros(N, dtype=jnp.int32)

        pad_idx = N
        x_flat_padded = jnp.concatenate([x_flat, jnp.zeros((1, self.d_model))], axis=0)

        for layer_idx in range(self.num_layers):
            
            # FIXED: Made the conditional function accept and return a single operand tuple
            def process_layer(operand):
                xf_padded, a_mask, d_used = operand
                
                # FIXED: Force static shapes using size and fill_value
                idx = jnp.where(a_mask, size=self.max_active, fill_value=pad_idx)[0]
                
                x_act = xf_padded[idx]
                x_act = self.blocks[layer_idx](x_act, deterministic=deterministic)

                exit_prob = self.routers[layer_idx](x_act).squeeze(-1)
                exit_dec = (exit_prob > self.exit_threshold) & (idx != pad_idx)

                # Safe Scatter Updates (mode='drop' ignores writes to pad_idx safely)
                depth_update = jnp.where(exit_dec, layer_idx + 1, 0)
                d_used_new = d_used.at[idx].add(depth_update, mode='drop')
                a_mask_new = a_mask.at[idx].set(~exit_dec, mode='drop')
                xf_padded_new = xf_padded.at[idx].set(x_act, mode='drop')
                
                return xf_padded_new, a_mask_new, d_used_new

            # FIXED: Avoid running lax.cond during model initialization to prevent Tracer leaks
            if self.is_initializing():
                x_flat_padded, active_mask, depth_used = process_layer((x_flat_padded, active_mask, depth_used))
            else:
                num_active = jnp.sum(active_mask)
                x_flat_padded, active_mask, depth_used = jax.lax.cond(
                    num_active > 0,
                    process_layer,
                    lambda op: op, 
                    (x_flat_padded, active_mask, depth_used)
                )

        x_flat = x_flat_padded[:-1]
        x_flat = self.norm_final(x_flat)
        logits = x_flat @ self.embed.embedding.T

        if return_depth:
            return logits.reshape(B, T, -1), depth_used.reshape(B, T)
        return logits.reshape(B, T, -1)

# ---------- 7. Training Example ----------
def train_jax_example():
    import optax
    from flax.training import train_state

    vocab_size, d_model, n_heads, d_ff = 5000, 256, 8, 512
    seq_len, batch_size, lr = 64, 8, 1e-3

    model = ChronoNyx(vocab_size, d_model, n_heads, d_ff, num_layers=4)
    rng = jax.random.PRNGKey(0)
    init_input = jnp.ones((batch_size, seq_len), dtype=jnp.int32)
    params = model.init(rng, init_input)['params']

    tx = optax.adamw(lr)
    state = train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)

    batch = jnp.array(jax.random.randint(rng, (batch_size, seq_len), 0, vocab_size))

    @jax.jit
    def train_step(state, batch):
        def loss_fn(params):
            logits = state.apply_fn({'params': params}, batch, deterministic=False)
            loss = optax.softmax_cross_entropy_with_integer_labels(
                logits[:, :-1], batch[:, 1:]
            ).mean()
            return loss
            
        grads = jax.grad(loss_fn)(state.params)
        return state.apply_gradients(grads=grads)

    state = train_step(state, batch)
    print("JAX training step completed successfully.")

if __name__ == "__main__":
    train_jax_example()