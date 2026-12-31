"""The durable outer process: download, split, draft, correct, check.

Temporal records each finished step. If the worker stops, or a step fails and is
retried, work continues from there: saved pages aren't fetched again, and a
model call isn't repeated because a later step broke.

Workflow code is replayed, so it must be deterministic. All reading, writing and
network access happens in activities. Transcripts are passed by reference, through
the store, because Temporal limits the size of what goes through its history.

Feature: PLN-001
Feature: PLN-002
"""

from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from estadodoestado.activities import Activities
    from estadodoestado.models import SessionRef

TASK_QUEUE = "plenary"
# Downloads have their own queue so that worker.py can run them one at a time.
DOWNLOAD_QUEUE = "parliament-downloads"

DOWNLOAD_RETRIES = RetryPolicy(
    initial_interval=timedelta(seconds=5),
    maximum_interval=timedelta(minutes=5),
    maximum_attempts=8,
    non_retryable_error_types=["AccessRefused", "PageNotFound", "UnexpectedPage"],
)
# When the free tier's daily limit is used up, wait for the next day: the pauses grow from
# a minute to twelve hours, and the last attempt comes after about thirty hours.
MODEL_RETRIES = RetryPolicy(
    initial_interval=timedelta(minutes=1),
    backoff_coefficient=3,
    maximum_interval=timedelta(hours=12),
    maximum_attempts=9,
    # These would only repeat.
    non_retryable_error_types=[
        "AuthenticationError",
        "BadRequestError",
        "MissingKey",
        "NotFoundError",
        "NoUsableAnswer",
        "PermissionDeniedError",
    ],
)
LOCAL_RETRIES = RetryPolicy(maximum_attempts=3)


@workflow.defn
class PlenarySummaryWorkflow:
    @workflow.run
    async def run(self, ref: SessionRef, summarise: bool = True) -> str:
        """Return the path of the summary, or "" when asked only to download."""
        total = await self._download(ref, 1)
        missing = await self._local(Activities.missing_pages, args=[ref, total])
        for number in missing:
            await self._download(ref, number)

        await self._local(Activities.split_session, args=[ref, total])
        if not summarise:
            return ""
        await self._model(Activities.draft_summary, ref)
        await self._model(Activities.correct_quotes, ref)
        return await self._local(Activities.check_summary, args=[ref])

    async def _download(self, ref: SessionRef, number: int) -> int:
        return await workflow.execute_activity_method(
            Activities.download_page,
            args=[ref, number],
            task_queue=DOWNLOAD_QUEUE,
            start_to_close_timeout=timedelta(minutes=1),
            retry_policy=DOWNLOAD_RETRIES,
        )

    async def _model(self, method, ref: SessionRef) -> None:
        await workflow.execute_activity_method(
            method,
            ref,
            start_to_close_timeout=timedelta(minutes=20),
            retry_policy=MODEL_RETRIES,
        )

    async def _local(self, method, args: list):
        return await workflow.execute_activity_method(
            method,
            args=args,
            start_to_close_timeout=timedelta(minutes=2),
            retry_policy=LOCAL_RETRIES,
        )
