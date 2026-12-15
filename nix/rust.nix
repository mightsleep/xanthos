# Toolchains as per-system options: other modules read `config.rust.*`,
# nobody touches fenix directly. Nightly is pinned through flake.lock.
{
  inputs,
  lib,
  flake-parts-lib,
  ...
}: let
  inherit (flake-parts-lib) mkPerSystemOption;
in {
  options.perSystem = mkPerSystemOption ({
    config,
    pkgs,
    system,
    ...
  }: let
    fenixPkgs = inputs.fenix.packages.${system};
    stdFor = target: fenixPkgs.targets.${target}.latest.rust-std;
    t = lib.types;
  in {
    options.rust = {
      nightly = lib.mkOption {
        type = t.package;
        description = "Nightly toolchain: rustc, cargo, clippy, rustfmt, rust-src, rust-analyzer.";
      };
      nightlyDev = lib.mkOption {
        type = t.package;
        description = "Nightly toolchain plus aarch64 std for local cross-checks.";
      };
      bareTargets = lib.mkOption {
        type = t.listOf t.str;
        default = ["x86_64-unknown-none" "aarch64-unknown-none-softfloat" "aarch64-unknown-none"];
        description = "Bare-metal targets built by nix/none.nix to verify `#![no_std]` (`alloc`) without SSE2/SIMD.";
      };
      bare = lib.mkOption {
        type = t.package;
        description = "Nightly rustc, cargo and clippy carrying core/alloc for every target in `bareTargets`.";
      };
      craneLib = lib.mkOption {
        type = t.raw;
        description = "Crane lib bound to `config.rust.nightly`.";
      };
    };

    config.rust = {
      nightly =
        ["rustc" "cargo" "clippy" "rustfmt" "rust-src" "rust-analyzer"]
        |> map (c: fenixPkgs.latest.${c})
        |> fenixPkgs.combine;

      nightlyDev = fenixPkgs.combine [
        config.rust.nightly
        (stdFor "aarch64-unknown-linux-gnu")
      ];

      # Prebuilt core and alloc: no `-Zbuild-std`, no network.
      bare =
        config.rust.bareTargets
        |> map stdFor
        |> (stds:
          fenixPkgs.combine (
            [fenixPkgs.latest.rustc fenixPkgs.latest.cargo fenixPkgs.latest.clippy]
            ++ stds
          ));

      craneLib = (inputs.crane.mkLib pkgs).overrideToolchain (_: config.rust.nightly);
    };
  });
}
