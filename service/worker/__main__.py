from .worker import Worker

print("Starting BOPTEST Worker")

if __name__ == '__main__':
    worker = Worker()
    worker.run()
