# Written with `|>`: evaluating it needs
# `extra-experimental-features = pipe-operators`.
{
  description = "xanthos: Unicode 18.0 normalization (UAX #15) at the speed of memory";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-parts = {
      url = "github:hercules-ci/flake-parts";
      inputs.nixpkgs-lib.follows = "nixpkgs";
    };
    # Every .nix under nix/ is a flake-parts module.
    import-tree.url = "github:vic/import-tree";
    fenix = {
      url = "github:nix-community/fenix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    # Cargo dependencies as derivations from Cargo.lock: checks run in the
    # sandbox without network.
    crane.url = "github:ipetkov/crane";
    # Formatting as a check and as `nix fmt`: one set of tools locally and in CI.
    treefmt-nix = {
      url = "github:numtide/treefmt-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    # RustSec advisory DB for offline `cargo audit`.
    advisory-db = {
      url = "github:rustsec/advisory-db";
      flake = false;
    };
    # Official Unicode 18.0.0 UAX #15 conformance test vectors, pinned so
    # `nix flake check` runs all 18k+ NormalizationTest.txt lines offline.
    unicode-norm-test = {
      url = "https://www.unicode.org/Public/18.0.0/ucd/NormalizationTest.txt";
      flake = false;
    };
  };

  outputs = inputs @ {flake-parts, ...}:
    flake-parts.lib.mkFlake {inherit inputs;} (inputs.import-tree ./nix);
}
