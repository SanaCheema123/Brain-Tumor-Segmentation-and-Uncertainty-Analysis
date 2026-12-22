
import os
import synapseclient

token = os.environ.get("SYNAPSE_TOKEN")

if not token:
    raise RuntimeError("Synapse token not found!")

syn = synapseclient.Synapse()

try:
    syn.login(authToken=token)
    print("Synapse login successful!")
    print("Synapse client:", synapseclient.__version__)

except Exception as e:
    print("Synapse login failed!")
    print(type(e).__name__, str(e))
