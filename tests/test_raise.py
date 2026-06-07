import portalocker
try:
    raise portalocker.exceptions
except Exception as e:
    print("Caught:", type(e), "str:", str(e))
