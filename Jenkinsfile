// Saffron Table CI/CD: Checkout -> Build -> Test -> Push (Docker Hub) -> Deploy (Minikube "llm").
//
// Runs on the Jenkins controller from jenkins/docker-compose.yml, which has the Docker CLI
// (using the host's Docker Engine through /var/run/docker.sock) and kubectl.
//
// Credentials (add them in Jenkins > Manage Jenkins > Credentials; never in git):
//   dockerhub-creds  Username with password: Docker Hub username + an access token (not your password)
//   kubeconfig-llm   Secret file: kubeconfig for the Minikube "llm" profile (README section 7)
//
// Images are tagged with the Jenkins build number, so every deployment maps to one build.

pipeline {
  agent any

  options {
    timestamps()
    disableConcurrentBuilds()          // builds share the host Docker daemon and disk
    buildDiscarder(logRotator(numToKeepStr: '10'))
    timeout(time: 120, unit: 'MINUTES') // the first build downloads ~1 GB of Python packages
    skipDefaultCheckout(true)          // checkout happens in the Checkout stage instead
  }

  parameters {
    booleanParam(name: 'PUSH', defaultValue: true,
      description: 'Push the images to Docker Hub (needs the dockerhub-creds credential).')
    booleanParam(name: 'DEPLOY', defaultValue: true,
      description: 'Deploy to the Minikube "llm" profile (needs it running and the kubeconfig-llm credential).')
  }

  environment {
    DOCKERHUB_CREDENTIALS_ID = 'dockerhub-creds'
    KUBECONFIG_CREDENTIALS_ID = 'kubeconfig-llm'
    REPO = "${env.DOCKERHUB_USERNAME ?: 'areeba428'}"   // Docker Hub namespace
    TAG = "${env.BUILD_NUMBER}"
    DOCKER_BUILDKIT = '1'
    SERVICES = 'base app mlflow wrapper'
  }

  stages {
    stage('Checkout') {
      steps {
        checkout scm
        sh 'git log -1 --format="%h %an: %s"'
      }
    }

    stage('Build') {
      steps {
        // Same script as local builds. Layers are cached on the host daemon, so after the first
        // build only changed code layers are rebuilt.
        sh 'DOCKERHUB_USERNAME="$REPO" bash scripts/build_images.sh "$TAG"'
        // Also move the local :latest tags, so `docker compose up` on this machine runs this build.
        sh 'for svc in $SERVICES; do docker tag "$REPO/saffron-$svc:$TAG" "$REPO/saffron-$svc:latest"; done'
        sh 'docker build -f docker/Dockerfile.test --build-arg BASE_IMAGE="$REPO/saffron-base:$TAG" -t "saffron-test:$TAG" .'
      }
    }

    stage('Test') {
      steps {
        sh '''
          rm -rf reports && mkdir -p reports
          # The test container runs offline (--network none). If the host HF cache path is set,
          # mount it so the tests that use the real embedding model run too; otherwise they skip.
          MODEL_MOUNT=""
          if [ -n "${HOST_HF_CACHE:-}" ]; then
            MODEL_MOUNT="-v ${HOST_HF_CACHE}:/models/hf_cache:ro"
          fi
          docker rm -f "saffron-test-$TAG" >/dev/null 2>&1 || true
          set +e
          docker run --name "saffron-test-$TAG" --network none --memory 2g $MODEL_MOUNT "saffron-test:$TAG"
          rc=$?
          set -e
          # The container is not given a host folder (paths would be host paths), so copy the report out.
          docker cp "saffron-test-$TAG:/tmp/reports/junit.xml" reports/junit.xml || true
          docker rm -f "saffron-test-$TAG" >/dev/null
          exit $rc
        '''
      }
      post {
        always { junit allowEmptyResults: true, testResults: 'reports/junit.xml' }
      }
    }

    stage('Push') {
      when { expression { params.PUSH } }
      steps {
        withCredentials([usernamePassword(credentialsId: env.DOCKERHUB_CREDENTIALS_ID,
                                          usernameVariable: 'DH_USER', passwordVariable: 'DH_TOKEN')]) {
          sh '''
            # Per-build Docker config, so the login token never lands in the Jenkins home volume.
            export DOCKER_CONFIG="$WORKSPACE/.docker-ci"
            mkdir -p "$DOCKER_CONFIG"
            echo "$DH_TOKEN" | docker login -u "$DH_USER" --password-stdin
            for svc in $SERVICES; do
              docker push "$REPO/saffron-$svc:$TAG"
              docker push "$REPO/saffron-$svc:latest"   # layers already uploaded: only a manifest
            done
            docker logout
          '''
        }
      }
    }

    stage('Deploy') {
      when { expression { params.DEPLOY } }
      steps {
        withCredentials([file(credentialsId: env.KUBECONFIG_CREDENTIALS_ID, variable: 'KUBECONFIG')]) {
          sh 'bash scripts/deploy_k8s.sh "$TAG"'
        }
      }
    }
  }

  post {
    always {
      sh '''
        rm -rf "$WORKSPACE/.docker-ci"
        # Drop this build's tags from the host (the :latest tags and Docker Hub copies stay),
        # then remove images no tag points to any more. Keeps disk use flat across builds.
        docker image rm "saffron-test:$TAG" >/dev/null 2>&1 || true
        for svc in $SERVICES; do
          docker image rm "$REPO/saffron-$svc:$TAG" >/dev/null 2>&1 || true
        done
        docker image prune -f >/dev/null
        df -h / | tail -1
      '''
    }
    success {
      echo "Build ${env.TAG} OK: images ${env.REPO}/saffron-{base,app,mlflow,wrapper}:${env.TAG}"
    }
    failure {
      echo '''Build failed. Common causes:
  - Build: Docker daemon unreachable from Jenkins (docker group id: DOCKER_GID in .env) or low disk (scripts/check_disk.sh).
  - Test:  see the Tests tab / reports/junit.xml.
  - Push:  missing or wrong "dockerhub-creds" credential (use a Docker Hub access token).
  - Deploy: missing "kubeconfig-llm" credential, or Minikube profile "llm" not running (minikube -p llm status).'''
    }
  }
}
