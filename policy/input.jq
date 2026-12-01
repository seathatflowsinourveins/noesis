def bol: "(?:\\A|(?<=\\n))";

# Keep the position of each ExecStart among the protected logical lines. Only
# its text can supply flag values. systemd continues past interleaved comments.
def unit_surface:
  gsub("\r\n"; "\n")
  | [scan(bol + "(?:[^\\n]*\\\\\\n(?:[ \\t]*[#;][^\\n]*\\n)*)*[^\\n]+")
     | select(test("^[ \\t]*(?:(?:Exec|Environment)[^= \\t\\n]*|PassEnvironment|UnsetEnvironment)[ \\t]*="))
     | gsub("\\\\\n"; " ")] as $lines
  | def start: test("^[ \\t]*ExecStart[ \\t]*=");
    {launch: ([$lines[] | select(start)] | join("\n")),
     fixed: [$lines[] | if start then null else . end]};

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
  unit: ($unit | unit_surface),
  base_unit: ($base_unit | unit_surface),
  previous_unit: ($previous_unit | unit_surface),
  live_up: ($justfile | just_items | just_surface($variables)),
  base_live_up: ($base | just_surface($variables)),
  previous_live_up: ($previous_justfile | just_items | just_surface($variables)),
  head_manifest: ($head_manifest | fromjson),
  base_manifest: (try ($base_manifest | fromjson) catch null),
  previous_manifest: (try ($previous_manifest | fromjson) catch null),
  changed_paths: ($paths | split("\u0000") | map(select(length > 0)))
}
