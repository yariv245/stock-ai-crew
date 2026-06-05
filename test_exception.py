import portalocker
import sys
import traceback

class DummyException(Exception):
    pass

e1 = TypeError(portalocker.exceptions)
e2 = AttributeError(portalocker.exceptions)
e3 = Exception(portalocker.exceptions)

print("e1:", str(e1))
print("e2:", str(e2))
print("e3:", str(e3))

# Wait, if yfinance raises a TypeError, str(e1) prints the module representation!
