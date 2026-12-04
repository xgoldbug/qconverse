"""clock: prints the local date and time. The arguments arrive as JSON on stdin (this tool takes none)."""
import datetime, json, sys

json.load(sys.stdin)  # read (and ignore) the arguments
print(datetime.datetime.now().astimezone().strftime("%A %Y-%m-%d %H:%M %Z"))
