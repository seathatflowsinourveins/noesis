variable "TAG" {
  default = "latest"
}

group "default" {
  targets = ["research", "sandbox", "xerj", "ibkr-paper"]
}

target "research" {
  context    = "."
  dockerfile = "docker/Dockerfile.research"
  tags       = ["tier0-sota-research:${TAG}"]
}

target "sandbox" {
  context    = "."
  dockerfile = "docker/Dockerfile.sandbox"
  tags       = ["tier0-sota-aideml-sandbox:${TAG}"]
}

target "xerj" {
  context    = "."
  dockerfile = "docker/Dockerfile.xerj"
  tags       = ["tier0-sota-xerj:${TAG}"]
}

target "ibkr-paper" {
  context    = "."
  dockerfile = "docker/Dockerfile.ibkr-paper"
  tags       = ["tier0-sota-ibkr-paper:${TAG}"]
}
