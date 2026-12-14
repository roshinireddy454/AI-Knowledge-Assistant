from slowapi import Limiter
from slowapi.util import get_remote_address

# Defined in its own module (not in main.py) so route files can import it
# without a circular import — main.py imports the routers, so the routers
# can't import the limiter back from main.py.
limiter = Limiter(key_func=get_remote_address)
