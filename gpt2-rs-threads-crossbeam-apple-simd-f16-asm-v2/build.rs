fn main() {
    #[cfg(target_arch = "aarch64")]
    {
        cc::Build::new()
            .file("src/kernels.s")
            .compile("kernels");
    }
}
