# Bare-metal `#![no_std]` (`alloc`) verification: `x86_64-unknown-none` turns
# SSE2 off (forcing the portable 64-bit SWAR tier and proving no SSE/AVX
# intrinsic leaks out), and aarch64 bare-metal targets verify portability.
{lib, ...}: {
  perSystem = {
    config,
    system,
    ...
  }: let
    craneLib = config.rust.craneLib.overrideToolchain (_: config.rust.bare);
    src = config.xanthos.src [];
    targets = lib.concatStringsSep " " config.rust.bareTargets;

    none = craneLib.mkCargoDerivation {
      inherit src;
      pname = "xanthos-none";
      inherit (config.xanthos) version;
      cargoArtifacts = null;
      buildPhaseCargoCommand = ''
        for target in ${targets}; do
          echo "== $target --no-default-features"
          cargo build --lib --release --target "$target" --no-default-features
          cargo clippy --lib --target "$target" --no-default-features -- -D warnings
        done
      '';
      installPhaseCommand = "mkdir -p $out";
      doCheck = false;
      meta.description = "bare-metal no_std + alloc builds across ${targets}";
    };
  in {
    checks = lib.optionalAttrs (system == "x86_64-linux") {xanthos-none = none;};
  };
}
