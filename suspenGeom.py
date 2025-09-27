import math
import numpy as np
import json
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class Car:
    def __init__(self, car_length, front_track, back_track, CoG_height, CoG_y_pos, front_geometry, rear_geometry):
        self.front_axle = Axle(front_track, front_geometry)
        self.rear_axle = Axle(back_track, rear_geometry)
        self.coordinates_zero = [0, 0, 0]
        self.coordinates_front = np.array([0, car_length/2 - CoG_y_pos, 0])
        self.coordinates_rear = np.array([0, car_length/2 + CoG_y_pos, 0])

    def get_roll_axis(self):
        pass


class Axle:
    def __init__(self, track, geometry):
        self.right_wheel = One_Wheel(geometry["right"])
        self.coordinates_contact_point = np.array([0, track / 2.0, 0])

    def get_roll_centre(self):
        pass


class One_Wheel:
    def __init__(self, geom):
        self.upper_wishbone = Wishbone(geom["upper"])
        self.lower_wishbone = Wishbone(geom["lower"])
        self.coordinates_wheel_zero = [0, 0, 0]
        self.camber_gain = 0

    def get_instant_centre(self):
        x_up, _, z_up = self.upper_wishbone.outside_pick_up.coordinates
        x_low, _, z_low = self.lower_wishbone.outside_pick_up.coordinates
        proj_up = self.upper_wishbone.direction_vector
        proj_low = self.lower_wishbone.direction_vector

        denom = proj_low[2] * proj_up[0] - proj_low[0] * proj_up[2]
        if abs(denom) < 1e-12:
            return [np.nan, np.nan]

        t = (proj_up[2] * (x_low - x_up) - proj_low[0] * (z_low - z_up)) / denom
        x_int = x_up + t * proj_up[0]
        z_int = z_up + t * proj_up[2]
        return [x_int, z_int]

    def get_kingpin_inclination(self):
        x_up, _, z_up = self.upper_wishbone.outside_pick_up.coordinates
        x_low, _, z_low = self.lower_wishbone.outside_pick_up.coordinates
        dx = x_up - x_low
        dz = z_up - z_low
        length = math.sqrt(dx**2 + dz**2)
        if length == 0: return 0
        return math.degrees(math.acos(dz / length))
    
    def get_scrub_radius(self):
        x_up, y_up, z_up = self.upper_wishbone.outside_pick_up.coordinates
        x_low, y_low, z_low = self.lower_wishbone.outside_pick_up.coordinates

        dx = x_up - x_low
        dy = y_up - y_low
        dz = z_up - z_low

        
        if abs(dz) < 1e-12:
            return float('nan')  
        t = -z_low / dz
        x_ground = x_low + t * dx
       

       
        contact_x, contact_y, contact_z = self.coordinates_wheel_zero 

     

        
        return x_ground - contact_x


    '''
    def get_scrub_radius(self):
        angle = math.radians(self.get_kingpin_inclination())
        x_up, _, z_up = self.upper_wishbone.outside_pick_up.coordinates
        x_low, _, z_low = self.lower_wishbone.outside_pick_up.coordinates
        length = math.sqrt((x_up - x_low)**2 + (z_up - z_low)**2)
        return length * math.sin(angle)
    '''

    def get_caster_angle(self):
        _, y_up, z_up = self.upper_wishbone.outside_pick_up.coordinates
        _, y_low, z_low = self.lower_wishbone.outside_pick_up.coordinates
        dy = y_up - y_low
        dz = z_up - z_low
        length = math.sqrt(dy**2 + dz**2)
        if length == 0: return 0
        return math.degrees(math.acos(dz / length))

    def get_mechanical_trail(self):
        x_up, y_up, z_up = self.upper_wishbone.outside_pick_up.coordinates
        x_low, y_low, z_low = self.lower_wishbone.outside_pick_up.coordinates

        dx = x_up - x_low
        dy = y_up - y_low
        dz = z_up - z_low

        
        if abs(dz) < 1e-12:
            return float('nan')  
        t = -z_low / dz
        y_ground = y_low + t * dy
       

       
        contact_x, contact_y, contact_z = self.coordinates_wheel_zero 

     

        
        return y_ground - contact_y

        angle = math.radians(self.get_caster_angle())
        _, y_up, z_up = self.upper_wishbone.outside_pick_up.coordinates
        _, y_low, z_low = self.lower_wishbone.outside_pick_up.coordinates
        length = math.sqrt((y_up - y_low)**2 + (z_up - z_low)**2)
        return length * math.sin(angle)


class Wishbone:
    def __init__(self, geom):
        self.outside_pick_up = PickUp(*geom["out"])
        self.inner_pick_up_front = PickUp(*geom["in_front"])
        self.inner_pick_up_back = PickUp(*geom["in_back"])

    @property
    def pick_up_inner(self):
        return (self.inner_pick_up_front.coordinates + self.inner_pick_up_back.coordinates) / 2.0

    @property
    def direction_vector(self):
        return self.outside_pick_up.coordinates - self.pick_up_inner


class PickUp:
    def __init__(self, x, y, z):
        self.position_x = x
        self.position_y = y
        self.position_z = z
        self.coordinates = np.array([self.position_x, self.position_y, self.position_z], dtype=float)

    def change_coordinates(self, new_x=None, new_y=None, new_z=None):
        if new_x is not None:
            self.position_x = new_x
        if new_y is not None:
            self.position_y = new_y
        if new_z is not None:
            self.position_z = new_z
        self.coordinates = np.array([self.position_x, self.position_y, self.position_z], dtype=float)



class Geometry:
    def __init__(self):
        self.front_geom = {
            "right": {
                "upper": {"out": [0, 0, 0], "in_front": [0, 0, 0], "in_back": [0, 0, 0]},
                "lower": {"out": [0, 0, 0], "in_front": [0, 0, 0], "in_back": [0, 0, 0]}
            },
        }
        self.rear_geom = {
            "right": {
                "upper": {"out": [0, 0, 0], "in_front": [0, 0, 0], "in_back": [0, 0, 0]},
                "lower": {"out": [0, 0, 0], "in_front": [0, 0, 0], "in_back": [0, 0, 0]}
            },
        }

    def set_geometry_point(self, axle, upper_or_lower, outer_or_inner, x, y, z):
        if axle == "front":
            self.front_geom["right"][upper_or_lower][outer_or_inner] = np.array([x, y, z])
        else:
            self.rear_geom["right"][upper_or_lower][outer_or_inner] = np.array([x, y, z])


class Points:
    def define_sphere(self, centre, radius, step):
        points = []
        centre = np.array(centre)
        for r in np.arange(0, radius, step):
            for alpha in np.arange(0, 2*math.pi, step/5*2*math.pi):
                for beta in np.arange(0, 2*math.pi, step/5*2*math.pi):
                    x = r*math.cos(alpha)*math.sin(beta) + centre[0]
                    y = r*math.sin(alpha)*math.sin(beta) + centre[1]
                    z = r*math.cos(beta) + centre[2]
                    points.append([x, y, z])
        return points

    def define_line(self, point_1, point_2, step, length):
        possible_points = []
        p1 = np.array(point_1, dtype=float)
        p2 = np.array(point_2, dtype=float)
        v1 = (p2 - p1)
        norm = np.linalg.norm(v1)
        if norm < 1e-12:
            v1 = np.array([0,0,1])
        else:
            v1 = v1 / norm * step
        point = p1.copy()
        for _ in np.arange(0, length, step):
            point += v1
            possible_points.append(point.tolist())
        return possible_points

    def intersection_sphere_line(self, line_point, line_vector, centre, radius, step):
        a = np.dot(line_vector, line_vector)
        b = 2 * np.dot((line_point - centre), line_vector)
        c = np.dot((line_point - centre), (line_point - centre)) - radius**2

        disc = b**2 - 4*a*c
        if disc < 0:
            return [], 0, 0
        t1 = (-b + math.sqrt(disc)) / (2 * a)
        t2 = (-b - math.sqrt(disc)) / (2 * a)

        point_1 = line_point + t1 * line_vector
        point_2 = line_point + t2 * line_vector
        length = int(np.linalg.norm(point_1 - point_2))
        return self.define_line(point_1, point_2, step, length), point_1, point_2

    def get_closest_point(self, line_point1, line_point2, point):
        v = np.array(line_point2)-np.array(line_point1)
        norm_v = np.dot(v,v)
        if norm_v < 1e-12:
            return np.array(line_point1, dtype=float)
        t = np.dot(np.array(point) - np.array(line_point1), v) / norm_v
        return np.array(line_point1) + t * v


class File:
    def __init__(self, file, method, data):
        if method == "write":
            with open(file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
        elif method == "read":
            with open(file, "r", encoding="utf-8") as f:
                self.output = json.load(f)


class Main:
    def __init__(self, axle, upper_or_lower, starting_point, scrub_radius, mechanical_trail):
        self.possible_points = []
        self.geom = Geometry()
        if axle.lower() == "front":
            self.geom.front_geom["right"][upper_or_lower]["out"] = starting_point
        else:
            self.geom.rear_geom["right"][upper_or_lower]["out"] = starting_point

        self.car = Car(car_length=1550, front_track=1200, back_track=1180,
                       CoG_height=330, CoG_y_pos=0,
                       front_geometry=self.geom.front_geom,
                       rear_geometry=self.geom.rear_geom)
        self.starting_point = self.to_wheel_local(starting_point, axle)
        self.point_in_floor, self.vector_of_line = self.define_outer_PickUp_line(
            self.starting_point, scrub_radius, mechanical_trail)
        File(file='points.json', method='write', data=self.possible_points)

    def to_wheel_local(self, point, axle="front"):
        if axle.lower() == "front":
            offset = self.car.front_axle.coordinates_contact_point
        else:
            offset = self.car.rear_axle.coordinates_contact_point
        return np.array(point) - offset

    def define_outer_PickUp_line(self, starting_point, scrub_radius, mechanical_trail):

        direction_vector = starting_point - np.array([mechanical_trail, scrub_radius, 0])
        return starting_point, direction_vector

    def find_near_points(self, aprox_coord, radius, step):
        self.possible_points = []
        aprox_coord = self.to_wheel_local(aprox_coord, "rear")
        pts, _, _ = Points().intersection_sphere_line(self.point_in_floor,
                                                      self.vector_of_line, aprox_coord, radius, step)
        self.possible_points.extend(pts)
        File(file='points.json', method='write', data=self.possible_points)
        if len(self.possible_points) == 0:
            print('the sphere does not touch the line, the closest point in the line to the given point is:')
            print(Points().get_closest_point(self.point_in_floor, self.starting_point, aprox_coord))
            points = Points().define_sphere(aprox_coord, radius, step)
            self.possible_points.extend(points)

    def get_parameter(self, axle, parameter):
        parameter = 'get_' + str(parameter).strip().lower()
        if axle.lower() == 'front':
            wheel = self.car.front_axle.right_wheel
        else:
            wheel = self.car.rear_axle.right_wheel
        method = getattr(wheel, parameter, None)
        if method:
            return method()
        return None

    def parameter_heatmap(self, points, axle="rear", parameter="scrub_radius"):
        values = []
        xs, ys, zs = [], [], []
        for p in points:
            if axle.lower() == "front":
                self.car.front_axle.right_wheel.lower_wishbone.outside_pick_up.change_coordinates(*p)
                self.car = Car(car_length=1550, front_track=1200, back_track=1180,
                       CoG_height=330, CoG_y_pos=0,
                       front_geometry=self.geom.front_geom,
                       rear_geometry=self.geom.rear_geom)
        
            else:
                self.car.rear_axle.right_wheel.upper_wishbone.outside_pick_up.change_coordinates(*p)
                self.car = Car(car_length=1550, front_track=1200, back_track=1180,
                       CoG_height=330, CoG_y_pos=0,
                       front_geometry=self.geom.front_geom,
                       rear_geometry=self.geom.rear_geom)

            value = self.get_parameter(axle, parameter)
            xs.append(p[0])
            ys.append(p[1])
            zs.append(p[2])
            values.append(value)

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        sc = ax.scatter(xs, ys, zs, c=values, cmap="viridis", s=30)

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(f"Heatmap of {parameter.replace('_',' ').title()}")
        fig.colorbar(sc, ax=ax, label=parameter)
        plt.show()


# Example run
prueba = Main("rear", "lower", [-3, 536, 130], 5, 20)
prueba.find_near_points([-6.1, 480, 265], 10, 0.1)
prueba.parameter_heatmap(prueba.possible_points)
