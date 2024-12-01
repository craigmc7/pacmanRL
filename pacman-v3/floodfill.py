from collections import deque
from board import boards
import math

def bfs(grid, start, end):
    queue = deque([[start]])
    seen = set([start])
    while queue:
        path = queue.popleft()
        x, y = path[-1]
        if x==end[0] and y==end[1]:
            return path
        for x2, y2 in ((x+1,y), (x-1,y), (x,y+1), (x,y-1)):
            if 0 <= x2 < 28 and 0 <= y2 < 31 and grid[y2][x2] in [0,7] and (x2, y2) not in seen:
                queue.append(path + [(x2, y2)])
                seen.add((x2, y2))

def floodFill(img, x, y):
    valid_path=[0,7,8]
    q = deque()

    # Rows and columns of the display
    
    m = len(img)
    n = len(img[0])

    # Append the position of the starting pixel 
    # of the component
    q.append((x, y))
    distance=0
    visited=[]

    # While the queue is not empty, i.e., the whole 
    # component having prevClr color
    # is not colored with newClr color
    while q:
        distance+=1
        # Dequeue the front node
        x, y = q.popleft()
        visited.append((x,y))
        if img[y][x] == 7:
            return x,y
        # Check if the adjacent pixels are valid and enqueue
        if x + 1 < n and img[y][x+1] in valid_path:
            if (x+1,y) not in visited:
                q.append((x + 1, y))
        if x - 1 >= 0 and img[y][x-1] in valid_path:
            if (x-1,y) not in visited:
                q.append((x - 1, y))
        if y + 1 < m and img[y+1][y] in valid_path:
            if (x,y+1) not in visited:
                q.append((x, y + 1))
        if y - 1 >= 0 and img[y-1][x] in valid_path:
            if (x,y-1) not in visited:
                q.append((x, y - 1))
