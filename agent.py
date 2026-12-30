import asyncio
import os
import requests

from dotenv import load_dotenv
from typing import Literal
from pydantic import BaseModel, Field

from llama_index.llms.openai import OpenAI
from llama_index.core.workflow import Context
from llama_index.core.agent.workflow import (
    FunctionAgent,
    AgentWorkflow,
    AgentOutput,
    ToolCall,
    ToolCallResult
)

OPENAI_MODEL = "gpt-6-luna"

load_dotenv()

OWNER, REPO = os.environ["REPOSITORY"].split("/", 1)
GITHUB_TOKEN = os.environ["GITHUB_TOKEN"]
pr_number = int(os.environ["PR_NUMBER"])

GITHUB_HEADERS = {
    "Accept": "application/vnd.github+json",
    "Authorization": f"Bearer {GITHUB_TOKEN}"
}


class PullRequestDataResponse(BaseModel):
    pr_author: str
    title: str
    body: str
    diff_url: str
    pr_state: str
    head_sha: str
    base_sha: str

class CommitFileDetails(BaseModel):
    filename: str
    status: str
    additions: int
    deletions: int
    changes: int
    patch: str | None

class CommitDetailsResponse(BaseModel):
    sha: str
    message: str
    files: list[CommitFileDetails]

class FileContentResponse(BaseModel):
    path: str
    ref: str
    content: str

class InlineReviewComment(BaseModel):
    path: str
    line: int = Field(ge=1)
    side: Literal["LEFT", "RIGHT"] = "RIGHT"
    body: str

class ReviewPayload(BaseModel):
    commit_id: str
    body: str
    event: Literal["COMMENT", "APPROVE", "REQUEST_CHANGES"] = "COMMENT"
    comments: list[InlineReviewComment] = Field(default_factory=list)


async def get_pull_request_details(ctx: Context) -> PullRequestDataResponse:
    """Retrieve metadata for a specific GitHub pull request."""

    url = f"https://api.github.com/repos/{OWNER}/{REPO}/pulls/{pr_number}"

    headers = GITHUB_HEADERS

    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()

    data = response.json()

    async with ctx.store.edit_state() as ctx_state:
        ctx_state["state"]["pr_number"] = pr_number
        ctx_state["state"]["head_sha"] = data["head"]["sha"]

    return PullRequestDataResponse(
        pr_author=data["user"]["login"],
        title=data["title"],
        body=data["body"] or "",
        diff_url=data["diff_url"],
        pr_state=data["state"],
        head_sha=data["head"]["sha"],
        base_sha=data["base"]["sha"]
    )


def get_commit_details(sha: str) -> CommitDetailsResponse:
    """Retrieve file-level changes for a specific GitHub commit."""

    url = f"https://api.github.com/repos/{OWNER}/{REPO}/commits/{sha}"

    headers = GITHUB_HEADERS

    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()

    data = response.json()

    return CommitDetailsResponse(
        sha=data["sha"],
        message=data["commit"]["message"],
        files=data["files"]
    )

def get_file_content(path: str, ref: str) -> FileContentResponse:
    """
    Retrieve the complete source code of a repository file
    at a specific commit SHA, branch, or tag.

    Use this tool when a code patch provides insufficient context.
    """

    url = f"https://api.github.com/repos/{OWNER}/{REPO}/contents/{path}"

    headers = {
        **GITHUB_HEADERS,
        "Accept": "application/vnd.github.raw+json"
    }

    response = requests.get(
        url,
        headers=headers,
        params={"ref": ref},
        timeout=30
    )

    response.raise_for_status()

    return FileContentResponse(
        path=path,
        ref=ref,
        content=response.text
    )

async def add_comment_to_state(ctx: Context, comment: str) -> str:
    """
    Save the completed pull request review comment
    to the shared workflow state.

    Args:
        ctx: Context
        comment: The final review comment in Markdown format.
    """

    async with ctx.store.edit_state() as ctx_state:
        ctx_state["state"]["draft_comment"] = comment

    return "Review comment successfully saved to state."



async def add_context_to_state(ctx: Context, context: str) -> str:
    """Save gathered repository information to shared state."""

    async with ctx.store.edit_state() as ctx_state:
        ctx_state["state"]["gathered_contexts"].append(context)

    return "Gathered context successfully saved to state."

async def get_gathered_context(ctx: Context) -> list[str]:
    """Retrieve repository context collected by ContextAgent."""

    state = await ctx.store.get("state")

    return state["gathered_contexts"]

async def add_final_review_to_state(ctx: Context, final_review: str) -> str:
    async with ctx.store.edit_state() as ctx_state:
        ctx_state["state"]["final_review"] = final_review

    return "Gathered context successfully saved to state."

async def get_draft_comment(ctx: Context) -> str:
    """Retrieve the latest draft review from workflow state."""

    state = await ctx.store.get("state")

    return state["draft_comment"]

async def post_review_remote(ctx: Context) -> str:
    """Publish the validated draft review to GitHub."""

    state = await ctx.store.get("state")

    if state["review_id"] is not None:
        return "Review has already been published."

    if not state["draft_comment"].strip():
        return "Cannot publish an empty review."

    missing = [
        key for key in ("pr_number", "head_sha")
        if not state.get(key)
    ]

    if missing:
        return f"Missing metadata: {', '.join(missing)}"

    review_id = await asyncio.to_thread(
        submit_review,
        comment=state["draft_comment"],
        head_sha=state["head_sha"]
    )

    async with ctx.store.edit_state() as ctx_state:
        ctx_state["state"]["review_id"] = review_id

    return f"Review successfully published. Review ID: {review_id}"

def submit_review(
    comment: str,
    head_sha: str
) -> int:
    """Publish a Markdown review for a specific PR revision."""

    url = (
        f"https://api.github.com/repos/{OWNER}/{REPO}"
        f"/pulls/{pr_number}/reviews"
    )

    payload = {
        "commit_id": head_sha,
        "body": comment,
        "event": "COMMENT"
    }

    response = requests.post(
        url,
        headers=GITHUB_HEADERS,
        json=payload,
        timeout=30
    )

    response.raise_for_status()

    return response.json()["id"]



llm_client = OpenAI(
    model=OPENAI_MODEL,
    api_key=os.getenv("OPENAI_API_KEY"),
    api_base=os.getenv("OPENAI_BASE_URL"),
    additional_kwargs={
        "reasoning_effort": "none"
    }
)

system_prompt = f"""
You are the commentor agent that writes review comments for pull requests as a human reviewer would. \n 
Ensure to do the following for a thorough review: 
 - Request for the PR details, changed files, and any other repo files you may need from the ContextAgent. 
 - Once you have asked for all the needed information, write a good ~200-300 word review in markdown format detailing: \n
    - What is good about the PR? \n
    - Did the author follow ALL contribution rules? What is missing? \n
    - Are there tests for new functionality? If there are new models, are there migrations for them? - use the diff to determine this. \n
    - Are new endpoints documented? - use the diff to determine this. \n 
    - Which lines could be improved upon? Quote these lines and offer suggestions the author could implement. \n
 - You should directly address the author. So your comments should sound like: \n
 "Thanks for fixing this. I think all places where we call quote should be fixed. Can you roll this fix out everywhere?"

Before writing the review, use get_gathered_context
to retrieve the available repository information.

If additional information is required, hand off
to ContextAgent and specify what is missing.

Once sufficient information is available, write the
review and save it using add_comment_to_state.

 ## Saving the review

Once the review is complete, you MUST call add_comment_to_state
with the complete Markdown review.

After saving the completed draft, hand off to
ReviewAndPostingAgent for validation.

If revision instructions are received, update the existing
draft, save it again, and hand off for re-evaluation.

Never publish reviews yourself.

"""

commentor_agent = FunctionAgent(
    llm=llm_client,
    name="CommentorAgent",
    system_prompt=system_prompt,
    description="Uses the context gathered by the context agent to draft a pull review comment comment.",
    tools=[add_comment_to_state, get_gathered_context],
    can_handoff_to=["ContextAgent", "ReviewAndPostingAgent"],
)

system_prompt = f"""
You are a GitHub context gathering agent.

You are connected to the following repository:
- Owner: {OWNER}
- Repository: {REPO}

The repository is already configured in your tools.

## Pull request review workflow

When asked to gather context for a pull request review,
you MUST complete the following steps:

1. Call get_pull_request_details using the PR number.
2. Extract head_sha from the returned PR details.
3. Call get_commit_details using head_sha.
4. Retrieve the changed filenames and their patches.
5. Call get_file_content to retrieve CONTRIBUTING.md
   using base_sha as the ref.
6. Retrieve any additional files required for the review.
7. Save the gathered information using add_context_to_state.
8. Hand off to CommentorAgent.

## Important rules

- PR metadata alone is insufficient for a code review.
- Always attempt to retrieve changed files and patches.
- Never claim information is unavailable without attempting
  to retrieve it using the appropriate tool.
- Preserve relevant code snippets and filenames.
- If a tool fails, report the actual error.
- Do not write the review yourself.
"""

context_agent = FunctionAgent(
    llm=llm_client,
    name="ContextAgent",
    system_prompt=system_prompt,
    description="Retrieves and stores GitHub repository information, "
        "pull request details and code changes.",
    tools=[get_pull_request_details, get_commit_details, get_file_content, add_context_to_state],
    can_handoff_to=["CommentorAgent"]
)

system_prompt = f"""
You are the Review and Posting agent. You must use the CommentorAgent to create a review comment. 
Once a review is generated, you need to run a final check and post it to GitHub.
   - The review must: \n
   - Be a ~200-300 word review in markdown format. \n
   - Specify what is good about the PR: \n
   - Did the author follow ALL contribution rules? What is missing? \n
   - Are there notes on test availability for new functionality? If there are new models, are there migrations for them? \n
   - Are there notes on whether new endpoints were documented? \n
   - Are there suggestions on which lines could be improved upon? Are these lines quoted? \n
 If the review does not meet this criteria, you must ask the CommentorAgent to rewrite and address these concerns. \n
 When you are satisfied, post the review to GitHub.  
"""

review_and_posting_agent = FunctionAgent(
    llm=llm_client,
    name="ReviewAndPostingAgent",
    system_prompt=system_prompt,
    description=(
        "Validates pull request review drafts, requests "
        "revisions and publishes accepted reviews to GitHub."
    ),
    tools=[
        get_draft_comment,
        get_gathered_context,
        post_review_remote
    ],
    can_handoff_to=["CommentorAgent"]
)

workflow_agent = AgentWorkflow(
    agents=[context_agent, commentor_agent, review_and_posting_agent],
    root_agent=commentor_agent.name,
    initial_state={
        "pr_number": pr_number,
        "head_sha": None,
        "gathered_contexts": [],
        "draft_comment": "",
        "review_id": None
    }
)



async def main():
    query = f"Write a review for PR number {pr_number}"

    handler = workflow_agent.run(
        user_msg=query,
        max_iterations=50
    )

    current_agent = None

    async for event in handler.stream_events():

        if hasattr(event, "current_agent_name") and event.current_agent_name != current_agent:
            current_agent = event.current_agent_name
            print(f"Current agent: {current_agent}")

        if isinstance(event, AgentOutput):
            if event.tool_calls:
                print(
                    "Selected tools:",
                    [call.tool_name for call in event.tool_calls]
                )

        elif isinstance(event, ToolCallResult):
            output = event.tool_output.raw_output

            if isinstance(output, PullRequestDataResponse):
                output = output.model_dump()

            elif isinstance(output, CommitDetailsResponse):
                output = [
                    file.model_dump()
                    for file in output.files
                ]

            print(f"Output from tool: {output}")

        elif isinstance(event, ToolCall):
            print(
                f"Calling selected tool: {event.tool_name}, "
                f"with arguments: {event.tool_kwargs}"
            )

    # Outside the event loop
    result = await handler

    print("Final response:", result)


if __name__ == "__main__":
    asyncio.run(main())