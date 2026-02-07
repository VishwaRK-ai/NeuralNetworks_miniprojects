#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jun 29 22:14:19 2025

@author: vishwesh
"""

from pyamaze import maze, agent
from queue import PriorityQueue


def h(cell1, cell2):
    # Heuristic distance
    x1, y1 = cell1
    x2, y2 = cell2
    return abs(x1 - x2) + abs(y1 - y2)


def AStar(m):
    # start and goal positions
    start = (m.rows, m.cols)  
    goal = (1, 1)             

    # PriorityQueue to extract cell with lowest f
    pq = PriorityQueue()
    pq.put((h(start, goal), h(start, goal), start))  # elements in queue: (priority, f, cell)

    # g: all at infinity initially
    g = {cell: float('inf') for cell in m.grid}
    g[start] = 0

    # f = g + h
    f = {cell: float('inf') for cell in m.grid}
    f[start] = h(start, goal)

    # note each explored cell with its previous cell
    came_from = {}

    while not pq.empty():
        _, _, current = pq.get()  # Get cell with lowest f

        if current == goal:
            break  # Path is found

        # Check all neighbors with no wall in between
        for d in 'NEWS':
            if m.maze_map[current][d] == 1:
                if d == 'N':
                    neighbor = (current[0] - 1, current[1])
                elif d == 'E':
                    neighbor = (current[0], current[1] + 1)
                elif d == 'W':
                    neighbor = (current[0], current[1] - 1)
                elif d == 'S':
                    neighbor = (current[0] + 1, current[1])

                # Calculate new g(current path length + 1 step)
                temp_g = g[current] + 1

                # If this path to neighbor is shorter, update 
                if temp_g < g[neighbor]:
                    came_from[neighbor] = current
                    g[neighbor] = temp_g
                    f[neighbor] = temp_g + h(neighbor, goal)
                    pq.put((f[neighbor], f[neighbor], neighbor))

    # If goal was never reached, return empty path
    if goal not in came_from:
        print("No path found from start to goal!")
        return {}

    # Reconstruct shortest path from goal to start
    path = {}
    cell = goal
    while cell != start:
        path[came_from[cell]] = cell
        cell = came_from[cell]

    return path


if __name__ == '__main__':
    print("Creating maze...")
    m = maze(10, 10)
    m.CreateMaze(loopPercent=20, theme='light') 

    print("Solving maze...")
    path = AStar(m)  
    print("Path found:", path)

    a = agent(m, footprints=True, shape='arrow')  
    m.tracePath({a: path},delay=100)  


    m.run()  # Show maze and path
