
import random
from faker import Faker

fake = Faker()

# Real Nepali district names
DISTRICTS = [
    "Kathmandu", "Lalitpur", "Bhaktapur", "Kaski", "Chitwan",
    "Morang", "Sunsari", "Rupandehi", "Kailali", "Jhapa"
]

# Nepali names (romanized)
FIRST_NAMES = [
    "Ram", "Shyam", "Hari", "Sita", "Gita", "Maya", "Sunita",
    "Bikash", "Prakash", "Rojina", "Asmita", "Dinesh", "Suresh",
    "Binod", "Kamala", "Sarita", "Priya", "Anita", "Rajesh", "Mohan"
]

LAST_NAMES = [
    "Sharma", "Thapa", "Karki", "Shrestha", "Poudel", "Adhikari",
    "Rai", "Tamang", "Gurung", "Magar", "Limbu", "Bhandari",
    "KC", "Basnet", "Rijal", "Dahal", "Koirala", "Subedi"
]

GENDER_OPTIONS = ["Male", "Female"]


def random_nepali_name() -> dict:
    return {
        "first": random.choice(FIRST_NAMES),
        "last": random.choice(LAST_NAMES),
    }


def random_dob() -> str:
    year = random.randint(1954, 2006)
    month = random.randint(1, 12)
    day = random.randint(1, 28)
    return f"{day:02d}/{month:02d}/{year}"


def random_citizenship_number() ->str:
    "Format : XX-XX-XX-XXXXX"
    district = random.randint(10 , 77)
    part2 = random.randint(10, 99)
    part3 = random.randint(10, 99)
    serial = random.randint(10000, 99999)
    return f"{district}-{part2}-{part3}-{serial}"
"""9 digit PAN"""
def random_pan_number() -> str:
    return str(random.randint(100000000,999999999))

# license format : "XX-XX-X-XXXXXXX"
def random_license_number() -> str:
    p1 = random.randint(10 , 77)
    p2 = random.randint(10, 99)
    p3 = random.randint(1 , 9)
    serial = random.randint(1000000 , 9999999)
    return f"{p1}-{p2}-{p3}-{serial}"
    
def random_address() ->str:
    district = random.choice(DISTRICTS)
    ward = random.randint(1, 32)
    return f"Ward NO. {ward}, {district}"


def generate_person() -> dict:
    name = random_nepali_name()
    return {
        "full_name": f"{name['first']} {name['last']}",
        "dob": random_dob(),
        "gender": random.choice(GENDER_OPTIONS),
        "address": random_address(),
        "district": random.choice(DISTRICTS),
        "citizenship_no": random_citizenship_number(),
        "pan_no": random_pan_number(),
        "license_no": random_license_number(),
        "issued_date": random_dob(),
        "issued_district": random.choice(DISTRICTS),
    }

