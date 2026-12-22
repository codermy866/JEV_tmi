from PIL import Image
from transformers import Qwen2VLImageProcessor

from phys_global import test
from phys_local import match, support
from phys_tokens import patches, t
from study import Path, np

p = next(Path("private/pixels").glob("[0-9]*.npz"))
a = np.load(p)["x"][:2]
proc = Qwen2VLImageProcessor(
    size={"shortest_edge": 224**2, "longest_edge": 224**2},
    patch_size=16,
    temporal_patch_size=2,
    merge_size=2,
    image_mean=[0.5] * 3,
    image_std=[0.5] * 3,
)
y = proc(images=[Image.fromarray(b) for b in a], return_tensors="pt")
print(y.image_grid_thw)
t.testing.assert_close(y.pixel_values, patches(t.tensor(a)), rtol=0, atol=1e-6)
x = t.randn(4, 3, 2, 16, 16, dtype=t.float64)
op = t.nn.Conv3d(3, 8, (2, 16, 16), stride=(2, 16, 16)).double()
t.testing.assert_close(
    op(x).flatten(1),
    t.nn.functional.linear(x.flatten(1), op.weight.flatten(1), op.bias),
)
X = t.tensor(
    np.stack([np.load("private/region/" + p.name)["aligned"]]), dtype=t.float32
).reshape(1, 12, 10, 16, 128)
u, m = match(X, "neighbor")
v, r = match(X, "reverse")
a, b = support(u[..., 0], m)
c, d = support(v[..., 0], r)
t.testing.assert_close(a, c.flip(2), atol=0.001, rtol=0.001)
assert b.max() <= 1.001
test()
print("PASS patch layout, projection, reverse and copy invariance")
