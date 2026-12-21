"""Find version views and mirror requirement Milestones on the board."""

import shlex

from syntax import OperationError


def requirements_view_urls(api, project_id):
    urls = {}
    after = None
    while True:
        project = api.graphql(
            """query($project:ID!,$after:String){
              node(id:$project){... on ProjectV2{
                url
                views(first:100,after:$after){
                  nodes{name number layout filter}
                  pageInfo{hasNextPage endCursor}
                }
              }}
            }""",
            project=project_id,
            after=after,
        )["node"]
        if not project or "views" not in project:
            raise OperationError("Requirements Project views are unavailable")
        page = project["views"]
        for view in page["nodes"]:
            if view["layout"] != "TABLE_LAYOUT":
                continue
            try:
                filters = shlex.split(view.get("filter") or "")
            except ValueError:
                continue
            name = view["name"]
            milestones = {term for term in filters if term.startswith("milestone:")}
            if milestones == {f"milestone:{name}"}:
                urls.setdefault(name, f"{project['url']}/views/{view['number']}")
        if not page["pageInfo"]["hasNextPage"]:
            return urls
        after = page["pageInfo"]["endCursor"]


def sync_requirements_project(api, project, issues):
    if not issues:
        return

    rows = {}
    after = None
    while True:
        board = api.graphql(
            """query($project:ID!,$field:ID!,$after:String){
              board:node(id:$project){... on ProjectV2{
                items(first:100,after:$after){
                  nodes{id content{... on Issue{id}} version:fieldValueByName(name:"Release version"){
                    ... on ProjectV2ItemFieldSingleSelectValue{optionId}
                  }}
                  pageInfo{hasNextPage endCursor}
                }
              }}
              field:node(id:$field){... on ProjectV2SingleSelectField{
                options{id name color description}
              }}
            }""",
            project=project["id"],
            field=project["version_field_id"],
            after=after,
        )
        if not board["board"] or not board["field"]:
            raise OperationError(
                "Requirements Project or its version field is unavailable"
            )
        items = board["board"]["items"]
        rows.update(
            (item["content"]["id"], item)
            for item in items["nodes"]
            if (item.get("content") or {}).get("id")
        )
        if not items["pageInfo"]["hasNextPage"]:
            break
        after = items["pageInfo"]["endCursor"]

    options = board["field"]["options"]
    versions = {
        issue["node_id"]: (issue.get("milestone") or {}).get("title")
        for issue in issues
    }
    missing = sorted(
        set(versions.values()) - {None, *(option["name"] for option in options)}
    )
    if missing:
        options = api.graphql(
            """mutation($input:UpdateProjectV2FieldInput!){
              updateProjectV2Field(input:$input){
                projectV2Field{... on ProjectV2SingleSelectField{options{id name}}}
              }
            }""",
            input={
                "fieldId": project["version_field_id"],
                "singleSelectOptions": [
                    {**option, "description": option["description"] or ""}
                    for option in options
                ]
                + [
                    {"name": name, "color": "BLUE", "description": ""}
                    for name in missing
                ],
            },
        )["updateProjectV2Field"]["projectV2Field"]["options"]
    option_ids = {option["name"]: option["id"] for option in options}

    for content_id, version in versions.items():
        item = rows.get(content_id)
        if item is None:
            item = api.graphql(
                """mutation($project:ID!,$content:ID!){
                  addProjectV2ItemById(input:{projectId:$project,contentId:$content}){item{id}}
                }""",
                project=project["id"],
                content=content_id,
            )["addProjectV2ItemById"]["item"]
        desired = option_ids.get(version)
        if (item.get("version") or {}).get("optionId") == desired:
            continue
        fields = {
            "projectId": project["id"],
            "itemId": item["id"],
            "fieldId": project["version_field_id"],
        }
        if desired:
            api.graphql(
                """mutation($input:UpdateProjectV2ItemFieldValueInput!){
                  updateProjectV2ItemFieldValue(input:$input){projectV2Item{id}}
                }""",
                input={**fields, "value": {"singleSelectOptionId": desired}},
            )
        else:
            api.graphql(
                """mutation($input:ClearProjectV2ItemFieldValueInput!){
                  clearProjectV2ItemFieldValue(input:$input){projectV2Item{id}}
                }""",
                input=fields,
            )
