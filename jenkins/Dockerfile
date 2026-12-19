# Jenkins controller for this project: Jenkins LTS + Docker CLI (talks to the host's Docker Engine
# through the mounted socket) + kubectl (deploys to the Minikube "llm" profile) + pinned plugins.
# Built by jenkins/docker-compose.yml. Nothing secret is baked in: the admin password comes from
# .env at runtime, Docker Hub and kubeconfig credentials are added in the Jenkins UI.
FROM jenkins/jenkins:2.580.3-lts-jdk21

# Versions match the host (Phase 0) so client and server behave the same.
ARG DOCKER_CLI_VERSION=29.10.2
ARG KUBECTL_MINOR=v1.38
ARG KUBECTL_VERSION=1.38.0

USER root
# Docker's own apt repo (download.docker.com) and pkgs.k8s.io: no GitHub downloads (403-prone here).
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates curl gnupg; \
    install -m 0755 -d /etc/apt/keyrings; \
    . /etc/os-release; \
    curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc; \
    echo "deb [signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian ${VERSION_CODENAME} stable" \
      > /etc/apt/sources.list.d/docker.list; \
    curl -fsSL "https://pkgs.k8s.io/core:/stable:/${KUBECTL_MINOR}/deb/Release.key" | gpg --dearmor -o /etc/apt/keyrings/kubernetes.gpg; \
    echo "deb [signed-by=/etc/apt/keyrings/kubernetes.gpg] https://pkgs.k8s.io/core:/stable:/${KUBECTL_MINOR}/deb/ /" \
      > /etc/apt/sources.list.d/kubernetes.list; \
    apt-get update; \
    # Resolve the exact package versions (apt version strings include distro suffixes).
    DCLI=$(apt-cache madison docker-ce-cli | awk -v v="$DOCKER_CLI_VERSION" '$3 ~ ":"v"-" {print $3; exit}'); \
    KCTL=$(apt-cache madison kubectl | awk -v v="$KUBECTL_VERSION" '$3 ~ "^"v"-" {print $3; exit}'); \
    test -n "$DCLI" && test -n "$KCTL"; \
    apt-get install -y --no-install-recommends "docker-ce-cli=$DCLI" docker-buildx-plugin "kubectl=$KCTL" git; \
    apt-get purge -y gnupg; apt-get autoremove -y; \
    rm -rf /var/lib/apt/lists/*; \
    docker --version; docker buildx version; kubectl version --client

USER jenkins
# Plugins are pinned in plugins.txt; jenkins-plugin-cli downloads them from the Jenkins update
# center (updates.jenkins.io / get.jenkins.io), not GitHub.
COPY --chown=jenkins:jenkins plugins.txt /usr/share/jenkins/ref/plugins.txt
RUN jenkins-plugin-cli --plugin-file /usr/share/jenkins/ref/plugins.txt --verbose 2>&1 | tail -5
