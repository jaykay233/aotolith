#include <stdio.h>
#include <riscv_vector.h>

int main(void) {
    printf("vlenb = %zu bytes\n", __riscv_vlenb());
    printf("VLEN  = %zu bits\n", __riscv_vlenb() * 8);
    printf("f32 lanes, m1 = %zu\n", __riscv_vsetvl_e32m1(9999));
    printf("f32 lanes, m2 = %zu\n", __riscv_vsetvl_e32m2(9999));
    printf("f32 lanes, m4 = %zu\n", __riscv_vsetvl_e32m4(9999));
    return 0;
}
