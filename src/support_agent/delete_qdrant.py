
def delete_collection(client,collection_name:str)->None:

    if client.collection_exists(collection_name=collection_name):
        client.delete_collection(collection_name=collection_name)
        print(f"Deleted collection: {collection_name}")

    else:
        print(f"The collection does not exist: {collection_name}")
