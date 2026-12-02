# Build the policy input from Git blobs without interpreting either checkout.
# The policy compares the whole unit file with the base. For the justfile it
# compares two line-level views, both against the base:
# - fixed (J1): every line outside a recipe body other than blank lines,
#   comments, attribute lines and recipe headers, in order. An indented line
#   belongs to the unindented line before it, so the continuation of a
#   multi-line assignment is compared too.
# - launch (J2): every recipe named live-up, in every OS variant, with its
#   attribute lines, header and body.
# Other recipes, comments and blank lines are free.
def just_surface:
  def header:
    test("^@?(?!(?:alias|export|import|mod|set|unexport)(?![A-Za-z0-9_-]))[A-Za-z_][A-Za-z0-9_-]*(?:[ \t][^:]*)?:(?!=)");
  def trim: if length > 0 and (last | test("^(?:#|[ \t]*$)")) then .[:-1] | trim else . end;
  def add_to_block($line): .blocks[(.blocks | length) - 1] += [$line];
  reduce (split("\n")[]) as $line ({fixed: [], blocks: [], attrs: [], owner: "top"};
    if $line | test("^[ \t]*$") or test("^#") then
      if .owner == "live-up" then add_to_block($line) else . end
    elif $line | test("^[ \t]") then
      if .owner == "top" then .fixed += [$line]
      elif .owner == "live-up" then add_to_block($line)
      else . end
    elif $line | test("^\\[.*\\][ \t]*$") then .attrs += [$line]
    elif $line | header then
      if $line | test("^@?live-up(?![A-Za-z0-9_-])")
      then .blocks += [.attrs + [$line]] | .owner = "live-up"
      else .owner = "recipe" end
      | .attrs = []
    else .fixed += [$line] | .owner = "top" | .attrs = [] end)
  | {launch: (.blocks | map(trim | join("\n")) | join("\n")), fixed};

{
  unit: {launch: $unit, fixed: []},
  base_unit: {launch: $base_unit, fixed: []},
  previous_unit: {launch: $previous_unit, fixed: []},
  live_up: ($justfile | just_surface),
  base_live_up: ($base_justfile | just_surface),
  previous_live_up: ($previous_justfile | just_surface),
  head_manifest: (try ($head_manifest | fromjson) catch null),
  base_manifest: (try ($base_manifest | fromjson) catch null),
  previous_manifest: (try ($previous_manifest | fromjson) catch null),
  changed_paths: ($paths | split("\u0000") | map(select(length > 0)))
}
