import requests
import concurrent.futures


def _check_env_health(url: str) -> bool:
    health_url = f"{url}/health"
    success = False
    try:
        response = requests.get(health_url, timeout=10)
        success = response.status_code == 200
    except Exception as e:
        print(f"Error checking health of {url}: {e}")
    return url, success


host_and_port_config = [
    {
        "host": "http://127.0.0.1",
        "manager_vm": [55008],
        # # "env": range(55200, 55216),
        "env": range(55200, 55232),
        # "host": "http://127.0.0.1",
        # "manager_vm": [55708],
        # "env": range(55710, 55742),
    },
    # ### these two are alive
    # {
    #     "host": "http://127.0.0.1",
    #     "manager_vm": [55008],
    #     # "env": range(55200, 55216),
    #     "env": range(55200, 55208),
    #     # "env": range(55200, 55212),
    # }, 
    # {
    #     "host": "http://127.0.0.1",
    #     "manager_vm": [55808],
    #     # "env": range(55810, 55842),
    #     # "env": range(55810, 55826),
    #     # "env": range(55810, 55834),
    #     "env": range(55810, 55866),
    # },
    ## this one is dead
    # {
    #     "host": "http://127.0.0.1",
    #     "manager_vm": [55608],
    #     "env": range(55610, 55642),
    # },
]

if __name__ == "__main__":
    env_list_str = []
    manager_vm_list_str = []
    for config in host_and_port_config:
        host = config["host"]
        for port in config["env"]:
            env_list_str.append(f"\"{host}:{port}\"")
        for port in config["manager_vm"]:
            manager_vm_list_str.append(f"\"{host}:{port}\"")

    print('#'*20)
    print("Environment ports:")
    print(f"total {len(env_list_str)} ports")
    print(", ".join(env_list_str))
    
    print('#'*20)
    print("Manager VM ports:")
    print(f"total {len(manager_vm_list_str)} ports")
    print(", ".join(manager_vm_list_str))

    
    ### check their health
    print('#'*20)
    print("Checking their health...")
    concurrency = 32
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = []
        for url in env_list_str:
            url = url.strip('"')
            future = executor.submit(_check_env_health, url)
            futures.append(future)

        all_success = []
        failed_urls = []
        for future in concurrent.futures.as_completed(futures):
            url, success = future.result()
            if not success:
                failed_urls.append(url)
            else:
                all_success.append(url)

    print(f"total {len(all_success)} ports are healthy")
    print(f"total {len(failed_urls)} ports are failed")
    for url in failed_urls:
        print(url)