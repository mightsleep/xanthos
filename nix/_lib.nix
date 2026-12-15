# Small functional combinators shared across nix/ modules.
# Leading `_` keeps import-tree off this file.
{lib}: let
  inherit (lib) concatLists listToAttrs mapAttrsToList nameValuePair;
in {
  # Build an attrset from a list via key and value projections.
  indexBy = keyFn: valFn: xs:
    xs
    |> map (x: nameValuePair (keyFn x) (valFn x))
    |> listToAttrs;

  # Map each attr `(k, v)` to a list of `nameValuePair`s and merge into one attrset.
  flatMapAttrs = f: attrs:
    attrs
    |> mapAttrsToList f
    |> concatLists
    |> listToAttrs;

  # Fold a list of attrsets left-to-right with `//`.
  mergeAttrsList = builtins.foldl' (acc: x: acc // x) {};
}
