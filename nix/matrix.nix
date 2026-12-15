# The CI matrix as data. Dimension x dimension = cells (`lib.cartesianProduct`),
# folded into crane derivations in `checks` through `|>`.
{lib, ...}: {
  perSystem = {
    config,
    system,
    ...
  }: let
    inherit (config.rust) craneLib;
    inherit (config.ohm) version normalizationTest;
    inherit (lib) concatMapStringsSep concatStringsSep nameValuePair listToAttrs filter;

    src = config.ohm.src [];

    # /proc/cpuinfo spells a few flags differently from rustc `-C target-feature`.
    cpuinfoFlag = f:
      {
        avx512vbmi2 = "avx512_vbmi2";
      }
      .${
        f
      }
      or f;

    hw = name: features: let
      plus = concatMapStringsSep "," (f: "+" + f) features;
      has =
        features
        |> map (f: "grep -qw ${cpuinfoFlag f} /proc/cpuinfo")
        |> concatStringsSep " && ";
    in {
      inherit name;
      label =
        if features == []
        then name
        else plus;
      rustflags = lib.optionalString (features != []) "-C target-feature=${plus}";
      guard = lib.optionalString (features != []) ''
        ${has} \
          || { echo "builder CPU lacks ${concatStringsSep "/" features}; cannot run this cell" >&2; exit 1; }
      '';
    };

    dims = {
      hw =
        [(hw "portable" [])]
        ++ lib.optionals (lib.hasPrefix "x86_64" system) [
          (hw "avx2" ["avx2" "bmi2" "popcnt"])
          (hw "avx512" ["avx512f" "avx512bw" "avx512vl" "avx512vbmi" "avx512vbmi2" "gfni" "bmi2" "popcnt"])
        ];
      features = [
        {
          name = "default";
          args = "";
          label = "";
          runTests = true;
        }
        {
          # `#![no_std]` + `alloc`: library only (integration tests use std dev-deps).
          name = "no-default";
          args = "--no-default-features";
          label = ", no default features (no_std + alloc)";
          runTests = false;
        }
      ];
    };

    combos = lib.cartesianProduct dims;
    cellName = c: "${c.hw.name}-${c.features.name}";

    common = {
      inherit src version;
      pname = "ohm";
      strictDeps = true;
      cargoExtraArgs = "";
      CARGO_PROFILE = "release";
    };

    depsFor = c:
      craneLib.buildDepsOnly (common
        // {
          pname = "ohm-deps-${cellName c}";
          cargoExtraArgs = c.features.args;
          RUSTFLAGS = c.hw.rustflags;
        });

    cell = kind: c: extra:
      common
      // {
        pname = "ohm-${kind}-${cellName c}";
        cargoArtifacts = depsFor c;
        cargoExtraArgs = c.features.args;
        RUSTFLAGS = c.hw.rustflags;
        meta.description = "${kind}, ${c.hw.label}${c.features.label}";
      }
      // extra;

    testCheck = c:
      craneLib.cargoNextest (cell "test" c {
        OHM_NORMALIZATION_TEST = normalizationTest;
        preCheck = c.hw.guard;
        partitions = 1;
        partitionType = "count";
      });

    clippyCheck = c:
      craneLib.cargoClippy (cell "clippy" c {
        cargoClippyExtraArgs =
          if c.features.runTests
          then "--all-targets -- -D warnings"
          else "--lib -- -D warnings";
      });

    doctestCheck = c:
      craneLib.cargoTest (cell "doctest" c {
        cargoTestExtraArgs = "--doc";
        preCheck = c.hw.guard;
        meta.description = "doctests, ${c.hw.label}";
      });

    testChecks =
      combos
      |> filter (c: c.features.runTests)
      |> map (c: nameValuePair "ohm-test-${cellName c}" (testCheck c))
      |> listToAttrs;

    clippyChecks =
      combos
      |> map (c: nameValuePair "ohm-clippy-${cellName c}" (clippyCheck c))
      |> listToAttrs;

    doctestChecks =
      combos
      |> filter (c: c.features.name == "default")
      |> map (c: nameValuePair "ohm-doctest-${c.hw.name}" (doctestCheck c))
      |> listToAttrs;
  in {
    checks =
      testChecks
      // clippyChecks
      // doctestChecks
      // {
        ohm-doc = craneLib.cargoDoc (common
          // {
            pname = "ohm-doc";
            cargoArtifacts = depsFor (lib.head combos);
            cargoDocExtraArgs = "--no-deps";
            RUSTDOCFLAGS = "-D warnings";
            meta.description = "rustdoc, warnings as errors";
          });
      };

    legacyPackages.ohmMatrix = {
      inherit system;
      cells = combos |> map cellName;
    };
  };
}
