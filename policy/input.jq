# Extract the complete indented Unix recipe as data, including lines after blank
# lines. Duplicate or missing definitions cannot select a different launch body.
def live_up:
  gsub("\r\n"; "\n")
  | [match("(?:\\A|(?<=\\n))\\[unix\\]\\nlive-up(?:[ \\t][^:\\n]*)?:\\n((?:[ \\t][^\\n]*(?:\\n|\\z)|\\n)+)"; "g")
     | .captures[0].string | sub("\\n+\\z"; "")]
  | if length == 1 then first else error("expected one Unix live-up recipe") end;

{
  unit: $unit,
  live_up: ($justfile | live_up),
  head_manifest: ($head_manifest | fromjson),
  base_manifest: (try ($base_manifest | fromjson) catch null),
  changed_paths: ($paths | split("\u0000") | map(select(length > 0))),
  previous_unit: $previous_unit,
  previous_live_up: ($previous_justfile | live_up),
  previous_manifest: (try ($previous_manifest | fromjson) catch null)
}
