"""Isolate the pre-registered v149 mentor route when there is time for one pair."""
from tools.eval import protocol_v149 as origins


ARMS = {'mentor': origins.ARMS['mentor']}
SOURCES = (origins, *origins.SOURCES)
Student = origins.Student
restore = origins.restore
