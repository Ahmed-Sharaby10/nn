# Understanding Tensor Shape and `dim` in PyTorch

## 1. What is a tensor?

If you have never worked with tensors before, don't worry. The easiest
way to understand a **tensor** is to think of it as a container that
stores numbers in an organized structure.

You may already know simpler structures:

-   A single number → **scalar**
-   A list of numbers → **vector**
-   A table of numbers → **matrix**
-   A collection of tables → a higher-dimensional tensor

PyTorch uses the word **tensor** for all of these.

For example:

``` python
import torch

x = torch.tensor(5)
```

Here, `x` contains only one number:

``` text
5
```

This is a **0-dimensional tensor**.

Now consider:

``` python
x = torch.tensor([10, 20, 30, 40])
```

This is a list of four numbers:

``` text
[10, 20, 30, 40]
```

This is a **1-dimensional tensor**.

Now:

``` python
x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])
```

This is a table:

``` text
1  2  3
4  5  6
```

This is a **2-dimensional tensor**.

The important idea is:

> A tensor's dimensions describe how many levels of organization are
> needed to reach an individual number.

------------------------------------------------------------------------

# 2. What does "shape" mean?

The **shape** tells you how many elements exist along each dimension.

Consider this tensor:

``` python
x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])
```

It has:

-   2 rows
-   3 columns

Therefore, its shape is:

``` text
(2, 3)
```

In PyTorch:

``` python
print(x.shape)
```

Output:

``` text
torch.Size([2, 3])
```

You can think of this as:

``` text
2 rows × 3 columns
```

So:

``` python
x.shape
```

answers the question:

> "How many elements are there along each dimension of this tensor?"

------------------------------------------------------------------------

# 3. The easiest way to understand shape

Let's start with an ordinary Python list.

``` python
numbers = [10, 20, 30, 40]
```

There are 4 numbers, so we can think of its size as:

``` text
4
```

In PyTorch:

``` python
x = torch.tensor([10, 20, 30, 40])
```

Its shape is:

``` python
x.shape
```

Output:

``` text
torch.Size([4])
```

There is only one number inside the shape because this tensor has one
dimension.

------------------------------------------------------------------------

## A 2D example

``` python
x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])
```

Visually:

``` text
        columns
        ↓  ↓  ↓
       ┌─────────
row →  │ 1  2  3
row →  │ 4  5  6
```

There are:

-   2 rows
-   3 columns

Therefore:

``` python
x.shape
```

gives:

``` text
torch.Size([2, 3])
```

The first number describes the first dimension:

``` text
2
```

The second number describes the second dimension:

``` text
3
```

------------------------------------------------------------------------

# 4. Shape with more than two dimensions

This is where tensors may initially seem confusing.

Suppose we have:

``` python
x = torch.zeros(2, 3, 4)
```

The shape is:

``` python
x.shape
```

Output:

``` text
torch.Size([2, 3, 4])
```

What does this mean?

It means the tensor has three dimensions:

``` text
2 × 3 × 4
```

You can imagine it as:

-   2 blocks
-   each block contains 3 rows
-   each row contains 4 numbers

Conceptually:

``` text
Block 1:

[ x x x x ]
[ x x x x ]
[ x x x x ]

Block 2:

[ x x x x ]
[ x x x x ]
[ x x x x ]
```

So:

``` text
shape = (2, 3, 4)
```

The total number of numbers is:

``` text
2 × 3 × 4 = 24
```

------------------------------------------------------------------------

# 5. `shape` versus number of dimensions

These two ideas are related but different.

For:

``` python
x = torch.zeros(2, 3, 4)
```

we have:

``` python
x.shape
```

which gives:

``` text
torch.Size([2, 3, 4])
```

But the number of dimensions is:

``` python
x.ndim
```

Output:

``` text
3
```

You can also use:

``` python
x.dim()
```

which gives:

``` text
3
```

So:

``` text
shape = (2, 3, 4)
number of dimensions = 3
```

A useful rule is:

> **The number of values inside `shape` is the number of dimensions.**

For example:

``` text
shape = (5)          → 1 dimension
shape = (2, 5)       → 2 dimensions
shape = (2, 5, 10)   → 3 dimensions
shape = (2, 5, 10, 3) → 4 dimensions
```

------------------------------------------------------------------------

# 6. What is `dim`?

The word **dimension** is often abbreviated as `dim`.

In PyTorch, you will frequently see:

``` python
dim=0
dim=1
dim=2
```

This tells PyTorch **which dimension you want an operation to work
along**.

This is one of the most important concepts to understand when working
with tensors.

There are two related uses of the word `dim`:

1.  `tensor.dim()` → asks **how many dimensions does this tensor have?**
2.  `dim=...` inside an operation → tells the operation **which
    dimension to operate along**

These are different.

------------------------------------------------------------------------

# 7. `tensor.dim()` --- how many dimensions?

Suppose:

``` python
x = torch.zeros(2, 3, 4)
```

Then:

``` python
x.dim()
```

returns:

``` text
3
```

Why?

Because:

``` text
shape = (2, 3, 4)
```

contains three dimensions.

You can think of:

``` python
x.dim()
```

as asking:

> "How many coordinates do I need to identify one number inside this
> tensor?"

For a tensor with shape:

``` text
(2, 3, 4)
```

you need three coordinates.

For example:

``` text
x[0][1][2]
```

has three indices:

``` text
0, 1, 2
```

Therefore it is a 3-dimensional tensor.

------------------------------------------------------------------------

# 8. Understanding dimension numbers: `dim=0`, `dim=1`, etc.

PyTorch numbers dimensions starting from **0**, not 1.

This is called **zero-based indexing**.

Suppose:

``` python
x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])
```

Its shape is:

``` text
(2, 3)
```

There are two dimensions:

``` text
dim=0
dim=1
```

We can visualize them like this:

``` text
        dim=1
       columns
       ↓  ↓  ↓
      ┌─────────
dim=0 │ 1  2  3
 rows │ 4  5  6
```

So:

-   `dim=0` corresponds to the first dimension
-   `dim=1` corresponds to the second dimension

Because dimensions start at zero:

``` text
first dimension  → dim=0
second dimension → dim=1
third dimension  → dim=2
fourth dimension → dim=3
```

------------------------------------------------------------------------

# 9. A very important example: `sum(dim=...)`

The easiest way to understand what `dim` means is to use `sum()`.

Consider:

``` python
x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])
```

So:

``` text
1  2  3
4  5  6
```

The shape is:

``` text
(2, 3)
```

## `sum(dim=0)`

Try:

``` python
x.sum(dim=0)
```

The result is:

``` text
tensor([5, 7, 9])
```

Why?

PyTorch adds along dimension 0:

``` text
1 + 4 = 5
2 + 5 = 7
3 + 6 = 9
```

So:

``` text
1  2  3
4  5  6
↓  ↓  ↓

5  7  9
```

Notice something important:

The dimension that we summed over disappeared.

Original shape:

``` text
(2, 3)
```

After:

``` python
x.sum(dim=0)
```

the shape is:

``` text
(3)
```

The dimension with size `2` was reduced.

------------------------------------------------------------------------

# 10. `sum(dim=1)`

Now try:

``` python
x.sum(dim=1)
```

The result is:

``` text
tensor([6, 15])
```

Why?

We add across each row:

``` text
1 + 2 + 3 = 6
4 + 5 + 6 = 15
```

So:

``` text
1  2  3  → 6
4  5  6  → 15
```

The resulting shape is:

``` text
(2)
```

Again, the dimension that was reduced disappeared.

------------------------------------------------------------------------

# 11. A useful mental model for `dim`

When you see:

``` python
some_operation(x, dim=k)
```

ask:

> "Which axis/direction is PyTorch operating along?"

For a 2D tensor:

``` text
        dim=1
       → → →
      1  2  3
dim=0 ↓
      4  5  6
```

A common source of confusion is that `dim=0` does **not** mean "first
row".

It means:

> "the first dimension of the tensor."

Similarly, `dim=1` means:

> "the second dimension of the tensor."

------------------------------------------------------------------------

# 12. Shape changes after operations

Understanding shape changes is extremely important in machine learning.

Suppose:

``` python
x = torch.zeros(2, 3, 4)
```

Then:

``` python
x.shape
```

is:

``` text
(2, 3, 4)
```

Now:

``` python
y = x.sum(dim=0)
```

The dimension at `dim=0` is reduced.

So:

``` text
(2, 3, 4)
 ↑
 removed
```

The result has shape:

``` text
(3, 4)
```

If instead:

``` python
y = x.sum(dim=1)
```

then:

``` text
(2, 3, 4)
    ↑
  removed
```

and the result has shape:

``` text
(2, 4)
```

Finally:

``` python
y = x.sum(dim=2)
```

gives:

``` text
(2, 3)
```

The general idea is:

``` text
Original:
(2, 3, 4)

sum(dim=0):
(3, 4)

sum(dim=1):
(2, 4)

sum(dim=2):
(2, 3)
```

------------------------------------------------------------------------

# 13. Why does this matter in machine learning?

You will frequently encounter tensors representing things such as:

-   images
-   text
-   batches of data
-   model inputs
-   model outputs
-   embeddings
-   attention scores

For example, suppose a neural network receives 32 images.

Each image has:

``` text
3 color channels
224 pixels high
224 pixels wide
```

A batch could therefore have shape:

``` text
(32, 3, 224, 224)
```

You might interpret this as:

``` text
32    → number of images
3     → color channels
224   → height
224   → width
```

This is a **4-dimensional tensor**.

Therefore:

``` python
images.dim()
```

would return:

``` text
4
```

and:

``` python
images.shape
```

would return:

``` text
torch.Size([32, 3, 224, 224])
```

------------------------------------------------------------------------

# 14. How to inspect a tensor in practice

When debugging PyTorch code, these are some of the most useful commands.

## Check the tensor itself

``` python
print(x)
```

## Check its shape

``` python
print(x.shape)
```

Example:

``` text
torch.Size([32, 128])
```

## Check the number of dimensions

``` python
print(x.dim())
```

or:

``` python
print(x.ndim)
```

## Check the total number of elements

``` python
print(x.numel())
```

For:

``` python
x = torch.zeros(2, 3, 4)
```

you get:

``` text
x.shape → torch.Size([2, 3, 4])
x.dim() → 3
x.numel() → 24
```

because:

``` text
2 × 3 × 4 = 24
```

------------------------------------------------------------------------

# 15. `shape[i]` --- inspecting one dimension

You can also access individual values in the shape.

Suppose:

``` python
x = torch.zeros(2, 3, 4)
```

Then:

``` python
x.shape[0]
```

gives:

``` text
2
```

``` python
x.shape[1]
```

gives:

``` text
3
```

``` python
x.shape[2]
```

gives:

``` text
4
```

Remember that Python uses zero-based indexing:

``` text
shape = (2, 3, 4)

shape[0] → 2
shape[1] → 3
shape[2] → 4
```

------------------------------------------------------------------------

# 16. Shape and indexing are connected

Consider:

``` python
x = torch.tensor([
    [10, 20, 30],
    [40, 50, 60]
])
```

Shape:

``` text
(2, 3)
```

You can access:

``` python
x[0, 0]
```

which gives:

``` text
10
```

and:

``` python
x[1, 2]
```

which gives:

``` text
60
```

Why are two indices needed?

Because the tensor has two dimensions.

The first index selects the position along `dim=0`.

The second index selects the position along `dim=1`.

So:

``` text
x[row, column]
```

can be thought of as:

``` text
x[dim=0 position, dim=1 position]
```

For example:

``` text
x[1, 2]

dim=0 → 1
dim=1 → 2
```

------------------------------------------------------------------------

# 17. A 3D example

Suppose:

``` python
x = torch.zeros(2, 3, 4)
```

Its shape is:

``` text
(2, 3, 4)
```

There are three dimensions:

``` text
dim=0 → size 2
dim=1 → size 3
dim=2 → size 4
```

To access one individual number, you need three indices:

``` python
x[0, 1, 2]
```

Here:

``` text
0 → position along dim=0
1 → position along dim=1
2 → position along dim=2
```

This is why a useful relationship exists:

> **An N-dimensional tensor needs N indices to directly identify one
> element.**

For example:

``` text
1D tensor → x[2]
2D tensor → x[1, 2]
3D tensor → x[0, 1, 2]
4D tensor → x[0, 1, 2, 3]
```

------------------------------------------------------------------------

# 18. `dim` does NOT mean "the size of the dimension"

This distinction is important.

Suppose:

``` python
x.shape
```

is:

``` text
(32, 128)
```

Then:

``` text
dim=0 → first dimension
dim=1 → second dimension
```

But the **sizes** are:

``` text
size of dim=0 → 32
size of dim=1 → 128
```

So:

``` text
dimension number ≠ dimension size
```

You can think of it like this:

``` text
                 shape
                   ↓
               (32, 128)
                ↓    ↓
             dim=0  dim=1
               ↓      ↓
             size    size
              32      128
```

------------------------------------------------------------------------

# 19. `size()` is another way to inspect shape

PyTorch also provides:

``` python
x.size()
```

For:

``` python
x = torch.zeros(2, 3, 4)
```

you get:

``` text
torch.Size([2, 3, 4])
```

This is essentially the same information as:

``` python
x.shape
```

You can also ask for a specific dimension:

``` python
x.size(0)
```

gives:

``` text
2
```

and:

``` python
x.size(1)
```

gives:

``` text
3
```

and:

``` python
x.size(2)
```

gives:

``` text
4
```

So these are commonly used:

``` python
x.shape
x.size()
x.dim()
x.ndim
```

------------------------------------------------------------------------

# 20. A complete example

Let's put everything together.

``` python
import torch

x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

print("Tensor:")
print(x)

print("Shape:")
print(x.shape)

print("Number of dimensions:")
print(x.dim())

print("Number of elements:")
print(x.numel())

print("First dimension size:")
print(x.shape[0])

print("Second dimension size:")
print(x.shape[1])

print("Sum along dim=0:")
print(x.sum(dim=0))

print("Sum along dim=1:")
print(x.sum(dim=1))
```

Expected output:

``` text
Tensor:
tensor([[1, 2, 3],
        [4, 5, 6]])

Shape:
torch.Size([2, 3])

Number of dimensions:
2

Number of elements:
6

First dimension size:
2

Second dimension size:
3

Sum along dim=0:
tensor([5, 7, 9])

Sum along dim=1:
tensor([ 6, 15])
```

------------------------------------------------------------------------

# 21. A simple way to remember everything

When you encounter a tensor, ask these questions in order.

### Question 1: What is its shape?

``` python
x.shape
```

For example:

``` text
(32, 128)
```

### Question 2: How many dimensions does it have?

``` python
x.dim()
```

For:

``` text
(32, 128)
```

the answer is:

``` text
2
```

### Question 3: What does each dimension represent?

This depends on your application.

For example:

``` text
(32, 128)
```

could mean:

``` text
32 examples
128 features per example
```

### Question 4: If an operation uses `dim`, which dimension is it talking about?

For:

``` python
x.sum(dim=0)
```

it means:

``` text
operate along the first dimension
```

For:

``` python
x.sum(dim=1)
```

it means:

``` text
operate along the second dimension
```

------------------------------------------------------------------------

# 22. Quick reference

  PyTorch expression   Meaning
  -------------------- --------------------------------
  `x.shape`            Shape of the tensor
  `x.size()`           Shape of the tensor
  `x.dim()`            Number of dimensions
  `x.ndim`             Number of dimensions
  `x.shape[0]`         Size of the first dimension
  `x.shape[1]`         Size of the second dimension
  `x.numel()`          Total number of elements
  `x.sum(dim=0)`       Sum along the first dimension
  `x.sum(dim=1)`       Sum along the second dimension

------------------------------------------------------------------------

# 23. The three concepts you should remember

If you are just starting with PyTorch, focus on these three ideas:

## 1. Shape

**Shape tells you the size of the tensor along every dimension.**

``` python
x.shape
```

Example:

``` text
(32, 128)
```

means:

``` text
32 × 128
```

------------------------------------------------------------------------

## 2. Dimension

**A dimension is one axis/level of the tensor.**

For:

``` text
(32, 128)
```

there are two dimensions:

``` text
dim=0 → size 32
dim=1 → size 128
```

------------------------------------------------------------------------

## 3. `dim=...`

When an operation has:

``` python
dim=0
```

or:

``` python
dim=1
```

it is being told **which dimension to operate along**.

For example:

``` python
x.sum(dim=0)
```

and:

``` python
x.sum(dim=1)
```

can produce different results because they operate along different
dimensions.

------------------------------------------------------------------------

# 24. Final mental picture

Think of a tensor as a box of numbers organized along axes.

For:

``` text
shape = (2, 3, 4)
```

you have:

``` text
              Tensor
                 │
       ┌─────────┼─────────┐
       │         │         │
     dim=0     dim=1     dim=2
       │         │         │
     size 2     size 3    size 4
```

And remember:

``` text
shape       → how big is it along each dimension?
dim()       → how many dimensions does it have?
dim=0       → operate along the first dimension
dim=1       → operate along the second dimension
dim=2       → operate along the third dimension
```

Once these concepts become comfortable, operations such as `sum`,
`mean`, `max`, `softmax`, `squeeze`, `unsqueeze`, `transpose`, and many
neural-network operations become much easier to understand.
