from typing import Annotated

import vernon_dsl as vd


@vd.kernel(workgroup_size=(64, 1, 1))
def bump(
    a: vd.TensorView[vd.f32, (vd.dyn,), vd.read_write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    i = gid[0]
    if i < vd.u32(a.shape[0]):
        a[i] = a[i] + 1.0
