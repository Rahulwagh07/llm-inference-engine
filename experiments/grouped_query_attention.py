import math
import torch

torch.manual_seed(42)

device = "cuda"

batch_size = 2
seq_len = 5
hidden_size = 576
num_heads = 9
num_kv_heads = 3

head_dim = hidden_size // num_heads
num_groups = num_heads // num_kv_heads
kv_dimm = num_kv_heads * head_dim

x = torch.randn(batch_size, seq_len, hidden_size, device=device)

w_q = torch.randn(hidden_size, hidden_size, device=device) * 0.02
w_k = torch.randn(hidden_size, kv_dim, device=device) * 0.02
w_v = torch.randn(hidden_size, kv_dim, device=device) * 0.02
w_o = torch.randn(hidden_size, hidden_size, device=device) * 0.02

# QKV projections
q = x @ w_q
k = x @ w_k
v = x @ w_v

print("Input:", x.shape)
print("Q projection:", q.shape)
print("K projection:", k.shape)
print("V projection:", v.shape)

# split into heads 
q = q.reshape(batch_size, seq_len, num_heads, head_dim)
k = k.reshape(batch_size, seq_len, num_kv_heads, head_dim)
v = v.reshape(batch_size, seq_len, num_kv_heads, head_dim)

# move heads before sequence dimension
q = q.transpose(1, 2)
k = k.transpose(1, 2)
v = v.transpose(1, 2)

print("\nAfter splitting heads:")
print("Q:", q.shape)
print("K:", k.shape)
print("V:", v.shape)

# share key and value heads
k_expanded = k.repeat_interleave(num_groups, dim=1)
v_expanded = v.repeat_interleave(num_groups, dim=1)

print("\n after expanding KV heads:")
print("k:", k_expanded.shape)
print("v:", v_expanded.shape)

# scaled dot product attention
scores = q @ k_expanded.transpose(-2, -1)
scores = scores / math.sqrt(head_dim)

print("\n scores:", scores.shape)

# casual mask
mask = torch.triu(
        torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
        diagonal=1
        )
scores = scores.masked_fill(mask, float("-inf")

#softmax
attention_weights = torch.softmax(scores, dim=-1)

print("\nfirst request, first head:")
print(attention_weights[0, 0])

# weighted sum of values
output = attention_weights @ v_expanded

print("\nAttention output:", output.shape)


# merge heads
output = output.transpose(1, 2)
output = outuput.contiguous().view(batch_size, seq_len, hidden_size)

print("merged outputs:", output.shape)
