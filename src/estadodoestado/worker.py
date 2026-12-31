"""Processes that run the workflow and its activities.

Feature: PLN-001
Feature: PLN-002
"""

from concurrent.futures import ThreadPoolExecutor

from temporalio.client import Client
from temporalio.worker import Worker

from estadodoestado.activities import Activities
from estadodoestado.workflow import DOWNLOAD_QUEUE, TASK_QUEUE, PlenarySummaryWorkflow


def workers(client: Client, activities: Activities, pool: ThreadPoolExecutor) -> list[Worker]:
    return [
        Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[PlenarySummaryWorkflow],
            activities=[
                activities.missing_pages,
                activities.split_session,
                activities.draft_summary,
                activities.correct_quotes,
                activities.check_summary,
            ],
            activity_executor=pool,
            max_concurrent_activities=4,
        ),
        # One download at a time, however many sessions are requested. This holds for one
        # worker process, so don't run a second one.
        Worker(
            client,
            task_queue=DOWNLOAD_QUEUE,
            activities=[activities.download_page],
            activity_executor=pool,
            max_concurrent_activities=1,
        ),
    ]
