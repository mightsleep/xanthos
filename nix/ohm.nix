# Shared per-system crate metadata and filtered source trees, following the
# same option-driven pattern as nix/rust.nix.
{
  inputs,
  lib,
  flake-parts-lib,
  ...
}: let
  inherit (flake-parts-lib) mkPerSystemOption;
  inherit (lib) mkOption types;
in {
  options.perSystem = mkPerSystemOption ({config, ...}: let
    cargo = config.rust.craneLib.filterCargoSources;
    named = name: path: _: baseNameOf path == name;
    suffix = s: path: _: lib.hasSuffix s (baseNameOf path);
    bin = suffix ".bin";
  in {
    options.ohm = {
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
        description = "Source filter predicates for `ohm.src`.";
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
              ([cargo bin] ++ extra)
              |> lib.any (keep: keep path type);
          };
        description = "Cargo sources + `src/tables.bin` + extra predicates.";
      };
      normalizationTest = mkOption {
        type = types.path;
        readOnly = true;
        default = inputs.unicode-norm-test;
        description = "Pinned Unicode 18.0.0 NormalizationTest.txt for offline sandbox checks.";
      };
    };

    config.packages.default = config.rust.craneLib.buildPackage {
      pname = "ohm";
      inherit (config.ohm) version;
      src = config.ohm.src [];
      strictDeps = true;
      cargoExtraArgs = "--lib --examples";
      doCheck = false;
      meta.description = "ohm library and examples (bench, tables)";
    };
  });
}
