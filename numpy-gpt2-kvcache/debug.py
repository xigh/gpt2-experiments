show_logs = False
show_traces = False


def debug_log(txt):
    global show_logs
    if show_logs:
        print(txt)


def trace_log(txt):
    global show_traces
    if show_traces:
        print(txt)
