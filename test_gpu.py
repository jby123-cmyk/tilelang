import torch
import tilelang
import tilelang.language as T


@tilelang.jit
def add_one_kernel():
    @T.prim_func
    def main(A: T.Tensor((1,), "float32")):
        with T.Kernel(1, threads=1):
            A[0] = A[0] + 1.0

    return main


if __name__ == "__main__":
    kernel = add_one_kernel()
    x = torch.zeros(1, device="cuda")
    kernel(x)
    print("result:", x.item())
