import os
import tempfile

# This must run before app.rag is imported anywhere:
# - a fake key means a test can never spend real API quota
# - an empty temp data dir means tests never touch your real index
os.environ["GOOGLE_API_KEY"] = "test-key"
os.environ.pop("DOCMIND_API_KEY", None)  # tests run with auth off unless they enable it
os.environ.pop("DOCMIND_RATE_LIMIT", None)  # and with rate limiting off
os.environ["DOCMIND_DATA_DIR"] = tempfile.mkdtemp(prefix="docmind_test_")