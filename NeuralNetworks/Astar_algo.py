#!/usr/bin/env python3 external sure wrong Rich age
# -*- coding: utf-8 -*-
"""
Final A* with searchPath, aPath (reverse), and fwdPath (forward)
"""

from pyamaze import maze, agent
from queue import PriorityQueue

def h(c1, c2):
    # Manhattan distance
    x1, y1 = c1
    x2, y2 = c2
    return abs(x1 - x2) + abs(y1 - y2)

def AStar(m):
    start = (m.rows, m.cols)  # start from bottom-right
    goal = (1, 1)             # goal is top-left

    pq = PriorityQueue()
    pq.put((h(start, goal), start))  # queue stores (f, cell)

    g = {cell: float('inf') for cell in m.grid}  # cost from start,initially infinity
    g[start] = 0

    f = {cell: float('inf') for cell in m.grid}  # total estimated cost, initially infinity
    f[start] = h(start, goal)

    came_from = {}     # maps each cell to where it came from
    searchPath = {}    # stores visited nodes

    while not pq.empty():
        _, curr = pq.get()

        if curr == goal:
            break

        # try all 4 directions from current cell
        for d in 'NEWS':
            if m.maze_map[curr][d] == 1:
                if d == 'N':
                    neighbour = (curr[0]-1, curr[1])
                elif d == 'S':
                    neighbour = (curr[0]+1, curr[1])
                elif d == 'E':
                    neighbour = (curr[0], curr[1]+1)
                elif d == 'W':
                    neighbour = (curr[0], curr[1]-1)

                if neighbour not in m.grid:
                    continue

                temp_g = g[curr] + 1  # cost to reach neighbour

                if temp_g < g[neighbour]:
                    came_from[neighbour] = curr
                    g[neighbour] = temp_g
                    f[neighbour] = temp_g + h(neighbour, goal)
                    pq.put((f[neighbour], neighbour))
                    searchPath[neighbour] = curr

    if goal not in came_from:
        return {}, {}, {}

    # reverse path (goal -> start)
    aPath = {}
    c = goal
    while c != start:
        aPath[came_from[c]] = c
        c = came_from[c]

    # forward path (start -> goal)
    fowdPath = {}
    c = start
    while c != goal:
        fowdPath[c] = aPath[c]
        c = aPath[c]

    return searchPath, aPath, fowdPath

if __name__ == '__main__':
    print("creating maze...")
    m = maze(10, 20)
    m.CreateMaze(loopPercent=25, theme='light')

    print("solving...")
    searchPath, aPath, fowdPath = AStar(m)

    if fowdPath:
        print(f"path found, len = {len(fowdPath)}")

        # agent that shows forward path 
        a1 = agent(m, m.rows, m.cols, shape='arrow', footprints=True)

        # agent to mark explored path
        a2 = agent(m, m.rows, m.cols, shape='square', color='blue')

        # agent that walks the reverse path
        a3 = agent(m, 1, 1, shape='square', filled=True, footprints=True)

        m.tracePath({a1: fowdPath}, delay=100)
        m.tracePath({a2: searchPath}, delay=100)
        m.tracePath({a3: aPath}, delay=100)

        m.run()
    else:
        print("no path found")
