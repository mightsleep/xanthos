# MSRV and current stable verification of the zero-dependency `#![no_std]` lib
# across every hardware target-feature tier on the host architecture.
{lib, ...}: {
  perSystem = {
    config,
    system,
    ...
  }: let
    src = config.xanthos.src [];
    inherit (config.xanthos) version;
    isX86 = lib.hasPrefix "x86_64" system;

    avx512 = "+avx512f,+avx512bw,+avx512vl,+avx512vbmi,+avx512bitalg,+avx512vbmi2,+gfni,+bmi2,+popcnt";

    mkLibCheck = name: craneLib: desc:
      craneLib.mkCargoDerivation {
        inherit src version;
        pname = name;
        cargoArtifacts = null;
        buildPhaseCargoCommand = ''
          cargo check --lib --no-default-features --offline
          ${lib.optionalString isX86 ''
            RUSTFLAGS="-C target-feature=+avx2,+bmi2,+popcnt" \
              cargo check --lib --no-default-features --offline
            RUSTFLAGS="-C target-feature=${avx512}" \
              cargo check --lib --no-default-features --offline
          ''}
        '';
        installPhaseCommand = "mkdir -p $out";
        doCheck = false;
        meta.description = desc;
      };
  in {
    checks = {
      xanthos-msrv =
        mkLibCheck "xanthos-msrv" config.rust.craneLibMsrv
        "MSRV ${config.rust.msrvVersion}: zero-dep no_std lib builds across all SIMD tiers";
      xanthos-stable =
        mkLibCheck "xanthos-stable" config.rust.craneLibStable
        "stable: zero-dep no_std lib builds across all SIMD tiers";
    };
  };
}
