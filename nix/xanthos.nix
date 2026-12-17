# Shared per-system crate metadata, typed matrix schema, and filtered source
# trees, following the same option-driven pattern as nix/rust.nix.
{
  inputs,
  lib,
  flake-parts-lib,
  ...
}: let
  inherit (flake-parts-lib) mkPerSystemOption;
  inherit (lib) mkOption types;

  hwSpec = types.submodule {
    options = {
      name = mkOption {
        type = types.str;
        description = "Short hardware cell name (e.g. portable, avx2, avx512).";
      };
      features = mkOption {
        type = types.listOf types.str;
        default = [];
        description = "rustc `-C target-feature` flags enabled for this cell.";
      };
      hostedCi = mkOption {
        type = types.bool;
        default = true;
        description = "Whether standard GitHub-hosted runners (`ubuntu-latest`) have these CPU features at runtime.";
      };
    };
  };

  profileSpec = types.submodule {
    options = {
      name = mkOption {
        type = types.str;
        description = "Cargo feature profile name.";
      };
      args = mkOption {
        type = types.str;
        default = "";
        description = "Cargo feature arguments passed to cargo.";
      };
      label = mkOption {
        type = types.str;
        default = "";
        description = "Human-readable suffix for derivation meta.description.";
      };
      hasDeps = mkOption {
        type = types.bool;
        default = true;
        description = "Whether this profile builds dev-dependencies (tests/examples) or is zero-dep lib-only.";
      };
    };
  };
in {
  options.perSystem = mkPerSystemOption ({
    config,
    system,
    ...
  }: let
    cargo = config.rust.craneLib.filterCargoSources;
    named = name: path: _: baseNameOf path == name;
    suffix = s: path: _: lib.hasSuffix s (baseNameOf path);
    bin = suffix ".bin";
    root = toString ./..;
    notExtra = path: _: let
      p = toString path;
    in
      p
      != "${root}/fuzz"
      && !(lib.hasPrefix "${root}/fuzz/" p)
      && p != "${root}/.github"
      && !(lib.hasPrefix "${root}/.github/" p);
  in {
    options.xanthos = {
      version = mkOption {
        type = types.str;
        readOnly = true;
        default = (lib.importTOML ../Cargo.toml).package.version;
        description = "The crate's version from Cargo.toml.";
      };
      keep = mkOption {
        type = types.raw;
        readOnly = true;
        default = {
          inherit named suffix bin;
          readme = named "README.md";
        };
        description = "Source filter predicates for `xanthos.src`.";
      };
      src = mkOption {
        type = types.functionTo types.path;
        readOnly = true;
        # Always keep `*.bin` (`src/tables.bin` enters via `include_bytes!`).
        # Named `source` so identical file sets share one store path.
        default = extra:
          lib.cleanSourceWith {
            src = ./..;
            name = "source";
            filter = path: type:
              notExtra path type
              && (
                ([cargo bin] ++ extra)
                |> lib.any (keep: keep path type)
              );
          };
        description = "Cargo sources + `src/tables.bin` + extra predicates.";
      };
      normalizationTest = mkOption {
        type = types.path;
        readOnly = true;
        default = inputs.unicode-norm-test;
        description = "Pinned Unicode 18.0.0 NormalizationTest.txt for offline sandbox checks.";
      };
      matrix = {
        hw = mkOption {
          type = types.listOf hwSpec;
          default =
            [{name = "portable";}]
            ++ lib.optionals (lib.hasPrefix "x86_64" system) [
              {
                name = "avx2";
                features = ["avx2" "bmi2" "popcnt"];
              }
              {
                name = "avx512";
                features = ["avx512f" "avx512bw" "avx512vl" "avx512vbmi" "avx512bitalg" "avx512vbmi2" "gfni" "bmi2" "popcnt"];
                hostedCi = false;
              }
            ];
          description = "Hardware target-feature cells for this system.";
        };
        profiles = mkOption {
          type = types.listOf profileSpec;
          default = [
            {
              name = "default";
              args = "";
              label = "";
              hasDeps = true;
            }
          ];
          description = "Cargo feature profiles crossed with `matrix.hw`.";
        };
      };
    };

    config.packages.default = config.rust.craneLib.buildPackage {
      pname = "xanthos";
      inherit (config.xanthos) version;
      src = config.xanthos.src [];
      strictDeps = true;
      cargoExtraArgs = "--lib --examples";
      doCheck = false;
      meta.description = "xanthos library and examples (bench, workload, tables)";
    };
  });
}
