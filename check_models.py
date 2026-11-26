from library_bot import get_client
client, model = get_client()
print("Base URL:", client.base_url)
print("Model being used:", model)
print("--- Models your key can use ---")
for m in client.models.list():
    print(m.id)
