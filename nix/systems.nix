# Target systems. The x86_64 SIMD hardware cells (AVX2, AVX-512/VBMI2+GFNI)
# are enabled on x86_64 only, see nix/matrix.nix.
{
  systems = ["x86_64-linux" "aarch64-linux"];
}
