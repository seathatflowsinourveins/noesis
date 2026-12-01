def bol: "(?:\\A|(?<=\\n))";

# Keep attributes, declaration text (including continuations) and indented
# bodies as source, without interpreting any expression from either checkout.
def just_items:
  # Just strings and bracketed expressions may span unindented lines. Consume
  # them as opaque spans so a declaration inside a literal cannot become an item.
  def strings: "\"\"\"(?m:.*?)\"\"\"|'''(?m:.*?)'''|```(?m:.*?)```|\"(?:\\\\[\\s\\S]|[^\"\\\\])*\"|'[^']*'|`[^`]*`";
  def spans:
    "(?<token>" + strings + "|#[^\\n]*|\\\\[\\s\\S]|[^\\n\\\\\"'`#()\\[\\]{}]++|\\g<group>){0}"
    + "(?<group>\\((?:\\g<token>|\\n)*\\)|\\[(?:\\g<token>|\\n)*\\]|\\{(?:\\g<token>|\\n)*\\}){0}";
  def attrs: "(?<attrs>(?:(?=\\[)\\g<group>[ \\t]*(?:#[^\\n]*)?\\n(?:(?:#[^\\n]*|[ \\t]*)\\n)*)*)";
  def line: "(?<line>[@A-Za-z_]\\g<token>*)(?=\\n|\\z)";
  def body: "(?<body>(?:\\n[ \\t][^\\n]*|\\n(?=\\n))*)";
  gsub("\r\n"; "\n")
  | [match(spans + bol + attrs + line + body; "g")
     | .captures | map(select(.name == "attrs" or .name == "line" or .name == "body")
                       | {key: .name, value: .string}) | from_entries];

def live_headers: map(select(.line | test("^@?[ \\t]*live-up(?=[ \\t:\\\\])")));
def unix_recipe: live_headers | map(select(.attrs | test("(?:\\[|,)[ \\t\\n]*unix[ \\t\\n]*(?=,|\\])")))
  | if length == 1 then first else null end;

def defines($name): .line | test("^(?:export[ \\t]+)?" + $name + "[ \\t]*:=");
def referenced_variables:
  . as $base
  | [(unix_recipe.body // "") | scan("\\{\\{[ \\t]*([A-Za-z_][\\w-]*)[ \\t]*\\}\\}") | first]
  | unique | map(. as $name | select(any($base[]; defines($name))));

def just_surface($variables):
  def declaration: .attrs + .line;
  . as $items | unix_recipe as $unix
  | {launch: ($unix.body | if . == null then null else ltrimstr("\n") end),
     fixed: {headers: [live_headers[] | .attrs + .line],
             directives: [.[] | select(.line | test("^(?:set\\s|(?:import|mod)\\b)"))
                          | declaration],
             definitions: [$variables[] as $name | $items[]
                           | select(defines($name))
                           | declaration]}};

($base_justfile | just_items) as $base
| ($base | referenced_variables) as $variables
| {
  # The policy compares the whole unit file with the base.
  unit: {launch: $unit, fixed: []},
  base_unit: {launch: $base_unit, fixed: []},
  previous_unit: {launch: $previous_unit, fixed: []},
  live_up: ($justfile | just_items | just_surface($variables)),
  base_live_up: ($base | just_surface($variables)),
  previous_live_up: ($previous_justfile | just_items | just_surface($variables)),
  head_manifest: (try ($head_manifest | fromjson) catch null),
  base_manifest: (try ($base_manifest | fromjson) catch null),
  previous_manifest: (try ($previous_manifest | fromjson) catch null),
  changed_paths: ($paths | split("\u0000") | map(select(length > 0)))
}
