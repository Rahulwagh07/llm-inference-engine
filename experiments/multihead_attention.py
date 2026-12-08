import math
import torch

torch.manual_seed(42)

device = "cuda"

batch_size=2
seq_len=5
hidden_size=576
num_heads=9

head_dim = hidden_size // num_heads

x = torch.randn(batch_size, seq_len, hidden_size, device=device)


w_q = torch.randn(hidden_size, hidden_size, device=device) * 0.02
w_k = torch.randn(hidden_size, hidden_size, device=device) * 0.02
w_v = torch.randn(hidden_size, hidden_size, device=device) * 0.02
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
k = k.reshape(batch_size, seq_len, num_heads, head_dim)
v = v.reshape(batch_size, seq_len, num_heads, head_dim)

# move heads before sequence dimension

q = q.transpose(1, 2)
k = k.transpose(1, 2)
v = v.transpose(1, 2)

print("\nafter splitting heads:")
print("Q:", q.shape)
print("K:", k.shape)
print("V:", v.shape)

# scaled dot product attention

scores = q @ k.transpose(-2, -1)
scores = scores / math.sqrt(head_dim)

print("\nScores:", scores.shape)

# casual mask

mask = torch.triu(
        torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
        diagonal=1
        )
scores = scores.masked_fill(mask, float("-inf"))

#softmax
attention_weights = torch.softmax(scores, dim=-1)

print("\n first request, first head:")
print(attention_weights[0, 0])

# weighted sum of values
output = attention_weights @ v

print("\n attention output:", output.shape)

# merge heads
output = output.transpose(1, 2)
output = output.contiguous().view(batch_size, seq_len, hidden_size)

print("merged output:", output.shape)

# output projection
output = output @ w_o

print("final output:", output.shape)
