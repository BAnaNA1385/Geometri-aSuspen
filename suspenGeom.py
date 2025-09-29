import math
import numpy as np
import json
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize
from fastapi import FastAPI, Request, Form
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
import io
import uvicorn
templates = Jinja2Templates(directory="templates")
app = FastAPI()
class Car:
    def __init__(self, car_length, front_track, back_track, CoG_height, CoG_y_pos, front_geometry, rear_geometry, mass_distribution):
        self.front_axle = Axle(front_track, front_geometry)
        self.rear_axle = Axle(back_track, rear_geometry)
        self.coordinates_zero = np.array([0.0, 0.0, 0.0])
        self.coordinates_front = np.array([car_length/2 - CoG_y_pos, 0, 0.0])
        self.coordinates_rear = np.array([-car_length/2 + CoG_y_pos, 0, 0.0])
        self.car_length = car_length
        self.mass_distribution = mass_distribution
        self.CoG_height = CoG_height

    def get_roll_axis(self):
        roll_centre_front = self.front_axle.get_roll_centre()
        roll_centre_back = self.rear_axle.get_roll_centre()
        return roll_centre_front-roll_centre_back

    def roll_centre_height(self):
        axis =  self.get_roll_axis()
        return axis[1]

    def get_front_pickUp_angle(self, anti_dive):
        return math.degrees(math.atan(self.CoG_height*anti_dive/(self.mass_distribution*self.car_length)))
    
    def get_rear_pickUp_angle(self, anti_lift):
        return math.degrees(math.atan(self.CoG_height*anti_lift/((100-self.mass_distribution)*self.car_length)))
    


class Axle:
    def __init__(self, track, geometry):
        self.right_wheel = OneWheel(geometry["right"])
        self.coordinates_contact_point = np.array([0.0, track / 2.0, 0.0])
        

    def get_roll_centre(self):
        instant_centre = self.right_wheel.get_instant_centre()
        vector = np.array(instant_centre) - self.coordinates_contact_point
        roll_centre = self.coordinates_contact_point + vector*0.5
        return roll_centre



class OneWheel:
    def __init__(self, geom):
        self.upper_wishbone = Wishbone(geom["upper"])
        self.lower_wishbone = Wishbone(geom["lower"])
        self.coordinates_wheel_zero = np.array([0.0, 0.0, 0.0])
        self.camber_gain = 0

    def get_instant_centre(self):
        x_up, y_up, z_up = self.upper_wishbone.outside_pick_up.coordinates
        x_low, y_low, z_low = self.lower_wishbone.outside_pick_up.coordinates
        proj_up = self.upper_wishbone.direction_vector
        proj_low = self.lower_wishbone.direction_vector

        denom = proj_low[2] * proj_up[1] - proj_low[1] * proj_up[2]
        if abs(denom) < 1e-12:
            return [np.nan, np.nan]

        t = (proj_up[2] * (y_low - y_up) - proj_low[0] * (z_low - z_up)) / denom
        y_int = y_up + t * proj_up[1]
        z_int = z_up + t * proj_up[2]
        return [0, y_int, z_int]

    def get_caster_angle(self):
        x_up, _, z_up = self.upper_wishbone.outside_pick_up.coordinates
        x_low, _, z_low = self.lower_wishbone.outside_pick_up.coordinates
        dx = x_up - x_low
        dz = z_up - z_low
        length = math.sqrt(dx**2 + dz**2)
        if length < 1e-12:
            return 0.0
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
        y_ground = y_low + t * dy
        _, _, contact_z = self.coordinates_wheel_zero
        return y_ground - self.coordinates_wheel_zero[0]

    def get_kingpin_inclination(self):
        _, y_up, z_up = self.upper_wishbone.outside_pick_up.coordinates
        _, y_low, z_low = self.lower_wishbone.outside_pick_up.coordinates
        dy = y_up - y_low
        dz = z_up - z_low
        length = math.sqrt(dy**2 + dz**2)
        if length < 1e-12:
            return 0.0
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
        x_ground = x_low + t * dx
        return x_ground - self.coordinates_wheel_zero[1]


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
        self.coordinates = np.array([x, y, z], dtype=float)

    def change_coordinates(self, new_x=None, new_y=None, new_z=None):
        coords = self.coordinates.copy()
        if new_x is not None:
            coords[0] = new_x
        if new_y is not None:
            coords[1] = new_y
        if new_z is not None:
            coords[2] = new_z
        self.coordinates = coords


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
        points = []
        p1, p2 = np.array(point_1, dtype=float), np.array(point_2, dtype=float)
        vec = p2 - p1
        norm = np.linalg.norm(vec)
        if norm < 1e-12:
            vec = np.array([0, 0, 1])
        else:
            vec = vec / norm * step
        point = p1.copy()
        for _ in np.arange(0, length, step):
            point += vec
            points.append(point.copy())
        return points

    def intersection_sphere_line(self, line_point, line_vector, centre, radius, step):
        line_point = np.array(line_point, dtype=float)
        line_vector = np.array(line_vector, dtype=float)
        centre = np.array(centre, dtype=float)
        a = np.dot(line_vector, line_vector)
        b = 2 * np.dot(line_point - centre, line_vector)
        c = np.dot(line_point - centre, line_point - centre) - radius**2

        disc = b**2 - 4*a*c
        if disc < 0:
            return [], None, None
        t1 = (-b + math.sqrt(disc)) / (2 * a)
        t2 = (-b - math.sqrt(disc)) / (2 * a)
        p1 = line_point + t1 * line_vector
        p2 = line_point + t2 * line_vector
        return self.define_line(p1, p2, step, int(np.linalg.norm(p2-p1)/step)), p1, p2

    def get_closest_point(self, line_point, line_vector, point):
        
        v =  np.array(point) -np.array(line_point) 
        return line_point + np.dot(v, np.array(line_vector))/ np.linalg.norm(line_vector)**2 * np.array(line_vector)


class File:
    def __init__(self, file, method, data=None):
        if method == "write":
            # Convert ndarrays to lists
            def convert(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                raise TypeError
            with open(file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4, default=convert)
        elif method == "read":
            with open(file, "r", encoding="utf-8") as f:
                self.output = json.load(f)


class Main:
    def __init__(self, starting_point_rear_low, starting_point_front_low, scrub_radius_front, mechanical_trail_front,  scrub_radius_back, mechanical_trail_back):
        self.possible_points_front = []
        self.possible_points_back = []
        self.geom = Geometry()
        
        self.geom.front_geom["right"]["lower"]["out"] = starting_point_front_low
        self.geom.rear_geom["right"]["lower"]["out"] = starting_point_rear_low

        self.car = Car(car_length=1550, front_track=1200, back_track=1180,
                       CoG_height=330, CoG_y_pos=0,
                       front_geometry=self.geom.front_geom,
                       rear_geometry=self.geom.rear_geom)
        self.starting_point_front, _ = self.to_wheel_local(starting_point_front_low, axle = "front")
        self.starting_point_back, _ = self.to_wheel_local(starting_point_rear_low, axle = "rear")
        self.point_in_floor_front, self.vector_of_line_front = self.define_outer_PickUp_line(
            self.starting_point_front, scrub_radius_front, mechanical_trail_front)
        self.point_in_floor_back, self.vector_of_line_back = self.define_outer_PickUp_line(
            self.starting_point_back, scrub_radius_back, mechanical_trail_back)
        
        File(file='pointsFront.json', method='write', data=self.possible_points_front)
        File(file='pointsBack.json', method='write', data=self.possible_points_back)

    def to_wheel_local(self, point, axle="front"):
        if axle.lower() == "front":
            offset = self.car.front_axle.coordinates_contact_point
        else:
            offset = self.car.rear_axle.coordinates_contact_point
        return np.array(point) - offset, offset

    def define_outer_PickUp_line(self, starting_point, scrub_radius, mechanical_trail):
        point_on_floor = [mechanical_trail, scrub_radius, 0]
        direction_vector = starting_point - np.array([mechanical_trail, scrub_radius, 0])
        return point_on_floor, direction_vector

    def find_near_points(self, aprox_coord, radius, step, axle):
        if axle == "front":
            self.possible_points_front = []
            aprox_coord, offset = self.to_wheel_local(aprox_coord, "front")
            pts, _, _ = Points().intersection_sphere_line(self.point_in_floor_front,
                                                        self.vector_of_line_front, aprox_coord, radius, step) 
            self.possible_points_front.extend(pts)
            File(file='points.json', method='write', data=self.possible_points_front)
            if len(self.possible_points_front) == 0:
                print('the front sphere does not touch the line, the closest point in the line to the given point is:')
                print(Points().get_closest_point(self.point_in_floor_front, self.vector_of_line_front, aprox_coord)+np.array(offset))
                points = Points().define_sphere(aprox_coord, radius, step)
                self.possible_points_front.extend(points)
        else:
            self.possible_points_back = []
            aprox_coord, offset = self.to_wheel_local(aprox_coord, "rear")
            pts, _, _ = Points().intersection_sphere_line(self.point_in_floor_back,
                                                        self.vector_of_line_back, aprox_coord, radius, step) 
            self.possible_points_back.extend(pts)
            File(file='points.json', method='write', data=self.possible_points_back)
            if len(self.possible_points_back) == 0:
                print('the rear sphere does not touch the line, the closest point in the line to the given point is:')
                print(Points().get_closest_point(self.point_in_floor_back, self.vector_of_line_back, aprox_coord)+np.array(offset))
                points = Points().define_sphere(aprox_coord, radius, step)
                self.possible_points_back.extend(points)
            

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
                self.geom.front_geom["right"]["upper"]["out"] = p
                self.car = Car(car_length=1550, front_track=1200, back_track=1180,
                       CoG_height=330, CoG_y_pos=0,
                       front_geometry=self.geom.front_geom,
                       rear_geometry=self.geom.rear_geom)
        
            else:
                self.geom.rear_geom["right"]["upper"]["out"] = p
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
        sc = ax.scatter(xs, ys, zs, c=values, cmap="viridis", s=10)

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(f"Heatmap of {parameter.replace('_',' ').title()}")
        fig.colorbar(sc, ax=ax, label=parameter)
        plt.show()

    def inner_pickUp_optimisation(self, RC_target, anti_lift_target, anti_dive_target):
        UL_in_r = vars[6:9]; LL_in_r = vars[9:12]
        rc = self.car.roll_centre_height()
        rc_err = (rc - RC_target)




# Example run
prueba = Main([-3, 536, 130],[0,0,0], 0, 0,0,0)
prueba.find_near_points([-10, 480, 265],1, 0.09, "rear")
prueba.parameter_heatmap(prueba.possible_points_back, parameter="mechanical_trail")
