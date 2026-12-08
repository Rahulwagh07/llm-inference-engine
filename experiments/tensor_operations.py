import torch

# create a tensor
x = torch.randn(2, 5, 576, device="cuda")

print("Original tensor")
print("Shape:", x.shape)
print("Strides:", x.stride())

# Reshape
y = x.reshape(2, 5, 9, 64)

print("Reshape")
print("Shape:", y.shape)
print("Strides:", y.stride())

# Permute
z = y.permute(0, 2, 1, 3)

print("Permute")
print("Shape:", z.shape)
print("Strides:", z.stride())

#Check contiguity
print("Contiguity")
print("Is contiguous:", z.is_contiguous())

# Make contiguous
z = z.contiguous()

print("Make contiguous")
print("Shape:", z.shape)
print("Strides:", z.stride())
print("Is contiguous:", z.is_contiguous())

# Broadcasting
bias = torch.randn(576, device="cuda")
result = x + bias

print("Broadcasting")
print("Input shape:", x.shape)
print("Bias shape:", bias.shape)
print("Output shape:", result.shape)

#matrix multiplication
a = torch.randn(2, 9, 5, 64, device="cuda")
b = torch.randn(2, 9, 64, 5, device="cuda")

c = a @ b

print("Batched matrix multiplication")
print("A shape:", a.shape)
print("B shape:", b.shape)
print("Output shape:", c.shape)

