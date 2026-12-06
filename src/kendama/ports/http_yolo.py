import json
from urllib.request import urlopen
from ..contracts import packet_from_service

class HTTPYolo:
    def __init__(self,url,timeout=.5,observation_mode='raw'):
        self.url=url;self.timeout=timeout;self.observation_mode=observation_mode
    def read(self):
        with urlopen(self.url,timeout=self.timeout) as response:
            return packet_from_service(json.load(response),self.observation_mode)
