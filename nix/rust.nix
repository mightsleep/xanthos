# Toolchains as typed per-system options: other modules read `config.rust.*`,
# nobody touches fenix directly. Nightly is pinned through flake.lock.
{
  inputs,
  lib,
  flake-parts-lib,
  ...
}: let
  inherit (flake-parts-lib) mkPerSystemOption;
  t = lib.types;
in {
  options.perSystem = mkPerSystemOption ({
    config,
    pkgs,
    system,
    ...
  }: let
    fenixPkgs = inputs.fenix.packages.${system};
    stdFor = target: fenixPkgs.targets.${target}.latest.rust-std;
    latest = name: fenixPkgs.latest.${name};
    combineWith = base: extra: fenixPkgs.combine (base ++ extra);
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
      miri = lib.mkOption {
        type = t.package;
        description = "Nightly toolchain with the miri component.";
      };
      msrvVersion = lib.mkOption {
        type = t.str;
        default = "1.89.0";
        description = "Declared MSRV matching rust-version in Cargo.toml.";
      };
      msrv = lib.mkOption {
        type = t.package;
        description = "Pinned stable toolchain at `msrvVersion`.";
      };
      stable = lib.mkOption {
        type = t.package;
        description = "Current stable toolchain from fenix (pinned through flake.lock).";
      };
      craneLib = lib.mkOption {
        type = t.raw;
        description = "Crane lib bound to `config.rust.nightly`.";
      };
      craneLibMsrv = lib.mkOption {
        type = t.raw;
        description = "Crane lib bound to `config.rust.msrv`.";
      };
      craneLibStable = lib.mkOption {
        type = t.raw;
        description = "Crane lib bound to `config.rust.stable`.";
      };
    };

    config.rust = {
      nightly =
        ["rustc" "cargo" "clippy" "rustfmt" "rust-src" "rust-analyzer"]
        |> map latest
        |> fenixPkgs.combine;

      nightlyDev =
        ["aarch64-unknown-linux-gnu"]
        |> map stdFor
        |> combineWith [config.rust.nightly];

      # Prebuilt core and alloc: no `-Zbuild-std`, no network.
      bare =
        config.rust.bareTargets
        |> map stdFor
        |> combineWith (["rustc" "cargo" "clippy"] |> map latest);

      miri = fenixPkgs.latest.withComponents ["rustc" "cargo" "rust-src" "miri"];

      msrv =
        (fenixPkgs.toolchainOf {
          channel = config.rust.msrvVersion;
          sha256 = "sha256-+9FmLhAOezBZCOziO0Qct1NOrfpjNsXxc/8I0c7BdKE=";
        })
        .minimalToolchain;

      stable = fenixPkgs.stable.minimalToolchain;

      craneLib =
        pkgs
        |> inputs.crane.mkLib
        |> (c: c.overrideToolchain (_: config.rust.nightly));

      craneLibMsrv =
        pkgs
        |> inputs.crane.mkLib
        |> (c: c.overrideToolchain (_: config.rust.msrv));

      craneLibStable =
        pkgs
        |> inputs.crane.mkLib
        |> (c: c.overrideToolchain (_: config.rust.stable));
    };
  });
}
