variable "TAG" {
  default = "latest"
}

group "default" {
  targets = ["research", "sandbox", "xerj"]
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
