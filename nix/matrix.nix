# The verification matrix as pure data: typed `xanthos.matrix.{hw, profiles}`
# crossed via `lib.cartesianProduct` and folded into crane derivations through
# `|>`. Zero-dep cells (`no-default`, `xanthos-doc`) skip `buildDepsOnly` entirely.
# Runtime test cells guard `/proc/cpuinfo` so an older CPU fails with a clear
# message instead of SIGILL; `legacyPackages.xanthosMatrix.ciChecks` lists every
# check runnable on standard GitHub `ubuntu-latest` (including `clippy-avx512`,
# excluding only AVX-512 runtime execution which requires Zen 4+/Ice Lake+).
{lib, ...}: let
  fn = import ./_lib.nix {inherit lib;};
  inherit (lib) concatMapStringsSep concatStringsSep filter optionalString;

  # `/proc/cpuinfo` spells a few flags differently from rustc `-C target-feature`.
  cpuinfoFlag = f:
    {
      avx512vbmi2 = "avx512_vbmi2";
      avx512bitalg = "avx512_bitalg";
    }
    .${
      f
    }
    or f;
in {
  perSystem = {
    config,
    pkgs,
    system,
    ...
  }: let
    inherit (config.rust) craneLib;
    inherit (config.xanthos) version normalizationTest;
    inherit (config.xanthos.matrix) hw profiles;

    src = config.xanthos.src [];
    hostTarget = pkgs.stdenv.hostPlatform.rust.rustcTarget;

    # Setting CARGO_BUILD_TARGET for non-hosted tiers (e.g. AVX-512) keeps
    # host build scripts (proc-macro2, icu_normalizer_data) off target RUSTFLAGS
    # so `xanthos-clippy-avx512-default` builds without SIGILL on AVX2 runners.
    targetArgs = h: lib.optionalAttrs (!h.hostedCi) {CARGO_BUILD_TARGET = hostTarget;};

    compileHw = spec: let
      plus = concatMapStringsSep "," (f: "+" + f) spec.features;
      hasAll =
        spec.features
        |> map (f: "grep -qw ${cpuinfoFlag f} /proc/cpuinfo")
        |> concatStringsSep " && ";
    in
      spec
      // {
        label =
          if spec.features == []
          then spec.name
          else plus;
        rustflags = optionalString (spec.features != []) "-C target-feature=${plus}";
        guard = optionalString (spec.features != []) ''
          ${hasAll} \
            || { echo "builder CPU lacks ${concatStringsSep "/" spec.features}; cannot run this cell" >&2; exit 1; }
        '';
      };

    hwCells = hw |> map compileHw;
    combos = lib.cartesianProduct {
      hw = hwCells;
      profile = profiles;
    };
    cellName = c: "${c.hw.name}-${c.profile.name}";

    common = {
      inherit src version;
      pname = "xanthos";
      strictDeps = true;
      cargoExtraArgs = "";
      CARGO_PROFILE = "release";
    };

    # Memoize `buildDepsOnly` once per hardware tier (3 derivations total, never
    # built for zero-dependency `no-default` or `xanthos-doc` cells).
    depsByHw =
      hwCells
      |> fn.indexBy (h: h.name) (h:
        craneLib.buildDepsOnly (common
          // targetArgs h
          // {
            pname = "xanthos-deps-${h.name}";
            RUSTFLAGS = h.rustflags;
          }));

    cellArgs = kind: c: extra:
      common
      // targetArgs c.hw
      // {
        pname = "xanthos-${kind}-${cellName c}";
        cargoArtifacts =
          if c.profile.hasDeps
          then depsByHw.${c.hw.name}
          else null;
        cargoExtraArgs = c.profile.args;
        RUSTFLAGS = c.hw.rustflags;
        meta.description = "${kind}, ${c.hw.label}${c.profile.label}";
      }
      // extra;

    testChecks =
      combos
      |> filter (c: c.profile.hasDeps)
      |> fn.indexBy (c: "xanthos-test-${cellName c}") (c:
        craneLib.cargoNextest (cellArgs "test" c {
          XANTHOS_NORMALIZATION_TEST = normalizationTest;
          preCheck = c.hw.guard;
          partitions = 1;
          partitionType = "count";
        }));

    clippyChecks =
      combos
      |> fn.indexBy (c: "xanthos-clippy-${cellName c}") (c:
        craneLib.cargoClippy (cellArgs "clippy" c {
          cargoClippyExtraArgs =
            if c.profile.hasDeps
            then "--all-targets -- -D warnings"
            else "--lib -- -D warnings";
        }));

    doctestChecks =
      hwCells
      |> fn.indexBy (h: "xanthos-doctest-${h.name}") (h:
        craneLib.cargoTest (common
          // targetArgs h
          // {
            pname = "xanthos-doctest-${h.name}";
            cargoArtifacts = depsByHw.${h.name};
            RUSTFLAGS = h.rustflags;
            cargoTestExtraArgs = "--doc";
            preCheck = h.guard;
            meta.description = "doctests, ${h.label}";
          }));

    docCheck = {
      # Zero runtime dependencies: `cargo doc --no-deps` needs no `buildDepsOnly`.
      xanthos-doc = craneLib.cargoDoc (common
        // {
          pname = "xanthos-doc";
          cargoArtifacts = null;
          cargoDocExtraArgs = "--no-deps";
          RUSTDOCFLAGS = "-D warnings";
          meta.description = "rustdoc, warnings as errors, zero-dep";
        });
    };

    # Checks that execute non-hosted-CI instructions (e.g. AVX-512 on Zen 3 GH runners).
    hostOnly =
      hwCells
      |> filter (h: !h.hostedCi)
      |> lib.concatMap (h: ["xanthos-test-${h.name}-default" "xanthos-doctest-${h.name}"]);
  in {
    checks = fn.mergeAttrsList [
      testChecks
      clippyChecks
      doctestChecks
      docCheck
    ];

    # Matrix metadata as plain data for future CI workflows (`plan` reads `ciChecks`
    # on standard hosted runners and `allChecks` on AVX-512 hardware).
    legacyPackages.xanthosMatrix = {
      inherit system hostOnly;
      cells = combos |> map cellName;
      allChecks = builtins.attrNames config.checks;
      ciChecks =
        config.checks
        |> builtins.attrNames
        |> filter (name: !(builtins.elem name hostOnly));
    };
  };
}
