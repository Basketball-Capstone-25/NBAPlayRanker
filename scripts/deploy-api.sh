#!/usr/bin/env bash
set -euo pipefail

settings=(--project="$PROJECT_ID" --region="$REGION")
backend_tree=$(git rev-parse HEAD:backend)
service_state() {
  gcloud run services describe "$SERVICE" "${settings[@]}" --format=json
}
live_revision() {
  service_state | jq -er '[.status.traffic[] | select(.percent == 100)] | if length == 1 then .[0].revisionName else error("Expected one revision serving all production traffic") end'
}
require_current_main() {
  local main_sha
  main_sha=$(gh api "repos/$GITHUB_REPOSITORY/git/ref/heads/main" --jq '.object.sha')
  if [[ "$main_sha" != "$GITHUB_SHA" ]]; then
    echo "A newer main commit is available. Its workflow will handle deployment." >&2
    return 1
  fi
}
check_ready() {
  local url=$1 status
  curl -fsS --retry 4 --retry-all-errors --max-time 60 "$url/ready" |
    jq -e '.ready == true and .features.playtypes == true and .features.saved_playtype_predictions == true' >/dev/null
  status=$(curl -sS --retry 3 --max-time 30 -o /dev/null -w '%{http_code}' "$url/meta/options")
  [[ "$status" == '401' ]] || { echo "Expected the protected API to request sign-in, got $status" >&2; return 1; }
}

previous=$(live_revision)
case "${1:?expected plan or release}" in
  plan)
    live_tree=$(gcloud run revisions describe "$previous" "${settings[@]}" --format=json | jq -r '.metadata.labels["backend-tree"] // ""')
    if [[ "$backend_tree" == "$live_tree" ]]; then
      echo "The serving revision already has this backend."
      echo 'changed=false' >> "$GITHUB_OUTPUT"
    else
      echo 'changed=true' >> "$GITHUB_OUTPUT"
    fi
    ;;
  release)
    require_current_main
    gcloud auth configure-docker "${IMAGE%%/*}" --quiet
    docker push "$IMAGE:$GITHUB_SHA"
    digest=$(docker image inspect "$IMAGE:$GITHUB_SHA" --format '{{index .RepoDigests 0}}')
    [[ "$digest" == "$IMAGE"@sha256:* ]]
    suffix="gh-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
    candidate="$SERVICE-$suffix"
    tag="$suffix"

    # Only our zero-traffic tag is removed on failure. If post-promotion verification
    # fails, restore the previously serving revision only while our candidate is live.
    cleanup() {
      local result=$?
      trap - EXIT
      if (( result != 0 )); then
        if [[ "$(live_revision)" == "$candidate" ]]; then
          gcloud run services update-traffic "$SERVICE" "${settings[@]}" --to-revisions="$previous=100"
        fi
        gcloud run services update-traffic "$SERVICE" "${settings[@]}" --remove-tags="$tag"
      fi
      exit "$result"
    }
    trap cleanup EXIT
    gcloud run services update "$SERVICE" "${settings[@]}" --image="$digest" \
      --service-account="$RUNTIME_ACCOUNT" --revision-suffix="$suffix" --tag="$tag" \
      --update-labels="backend-tree=$backend_tree,source-commit=$GITHUB_SHA" --no-traffic

    candidate_url=$(service_state | jq -er --arg tag "$tag" --arg rev "$candidate" '.status.traffic[] | select(.tag == $tag and .revisionName == $rev) | .url')
    check_ready "$candidate_url"
    require_current_main
    [[ "$(live_revision)" == "$previous" ]]
    gcloud run services update-traffic "$SERVICE" "${settings[@]}" --to-revisions="$candidate=100" --remove-tags="$tag"
    [[ "$(live_revision)" == "$candidate" ]]
    check_ready "$(service_state | jq -er '.status.url')"
    echo "Cloud Run is serving $candidate at $GITHUB_SHA."
    ;;
  *) exit 2 ;;
esac
